"""Paired fresh natural-text verification of the single fixed, weight-only RMS solution."""

import argparse
import gc
import math
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256 as digest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from compression_nll import load_checkpoint
import confirm_qwen15b_basis_anchored_context as utility
import confirm_qwen15b_joint_tail_posterior as previous_iv
from eval_qwen15b_row_trust_role_attribution import inputs as historical_languages
from export_qwen15b_rms_response import ARM, BASE, PREVIOUS, REPORT, WORK
import fetch_qwen15b_row_trust_opus as release
from report_query_frontier import relative, save as csv_save
from score_qwen15b_rank512_fisher import check_files, install_link
from score_qwen15b_split_tail_directions import PAIRS, REPORT as SPLIT, TEACHER, WINDOW, archived_lines
from score_qwen15b_vocab_subspace import model_for, read, token_hash
from tokenizers import Tokenizer

from drydistill.eval_data import sha256
from drydistill.eval_run import save
from drydistill.eval_score import batches, score_task, wiki_windows


OUT = REPORT / "natural_confirmation"
SALT = "qwen15b-rms-response-fresh-natural-v1"


def manifest():
    root = WORK / "official_natural_opus"
    root.mkdir(exist_ok=True)
    target = root / "manifest.json"
    if not target.exists():
        jobs = [(pair, offset) for pair in sorted(set(PAIRS.values())) for offset in
                (range(114688, 114688 + 1536 * 8, 1536) if pair == "en-hi" else range(910000, 910000 + 4096 * 8, 4096))]
        with patch.object(release, "OUT", root), ThreadPoolExecutor(max_workers=12) as pool:
            records = [{**r, "use": "fresh_official"} for r in pool.map(release.fetch, jobs)]
        save(target, {"repo": release.REPO, "revision": release.REVISION, "split": "train", "files": records})
    return target


def novel_languages(tokenizer, old_plan):
    previous = read(PREVIOUS / "natural_confirmation/protocol.json")["new_languages"]
    old_manifest = Path(previous["official_manifest"])
    published = archived_lines(old_manifest, "fresh_official", True)
    old_known = previous_iv.known_lines
    def known_exclusions(training, tok):
        seen, paths = old_known(training, tok)
        seen.update(previous_iv.normalize(text) for pair in published.values() for sides in pair.values() for text in sides.values())
        return seen, [*paths, old_manifest]
    with patch.multiple(previous_iv, SALT=SALT, known_lines=known_exclusions, official_test=lambda _split: manifest()):
        return previous_iv.language_data(tokenizer, old_plan, "train")


def fresh_c4(tokenizer, previous):
    known_hosts = utility.old_c4_hosts_and_texts
    previous_protocols = [*SPLIT.parent.glob("qwen15b_*/natural_confirmation/protocol.json"),
                          *SPLIT.parent.glob("qwen15b_*/strict_confirmation/protocol.json")]
    previous_protocols = [path for path in sorted(previous_protocols) if REPORT not in path.parents]
    def exclusions():
        hosts, hashes, paths = known_hosts()
        for record in previous_protocols:
            for row in read(record).get("new_c4", {}).get("records", []):
                hosts.add(row["host"])
                hashes.add(row["text_sha256"])
            paths[str(record)] = sha256(record)
        return hosts, hashes, paths
    with patch.multiple(utility, SALT=SALT, REPORT=REPORT, FRESH_C4_DOCS=96, old_c4_hosts_and_texts=exclusions):
        return utility.c4_data(tokenizer, previous)


def historical_scope(tokenizer, mapping):
    rows = historical_languages(tokenizer)["new_ru"]
    rare = {row: [(i, token) for i, token in enumerate(seq[1:]) if mapping["tail_to_prototype"][token] >= mapping["physical_size"]]
            for row, seq in rows}
    selected = {key: (seq, rare[key]) for key, seq in rows if rare[key]}
    if len(selected) != 3 or sum(len(x[1]) for x in selected.values()) != 7:
        raise ValueError("Historical diagnostic no longer matches seven true rare targets")
    return selected, {"scope": "Already exposed historical target positions for read-only diagnosis, never model selection or primary verdict",
                       "documents": {key: {"sequence_sha256": token_hash(seq), "positions": hits} for key,(seq,hits) in selected.items()}}


def prepare():
    candidate = read(REPORT / "construction.json")
    stock = candidate["source_anchor"]
    original = read(PREVIOUS / "plan.json")
    old = read(SPLIT / "plan.json")
    tokenizer = Tokenizer.from_file(str(Path(stock["path"]) / "tokenizer.json"))
    new_c4, description = fresh_c4(tokenizer, old)
    docs, languages = novel_languages(tokenizer, original)
    diagnostic, diagnostic_note = historical_scope(tokenizer, read(Path(stock["path"]) / "mapping.json"))
    def items(groups, context):
        return list(batches([window for name,tokens in groups for window in wiki_windows(name,tokens,context)],
                            utility.SETTINGS["tokens_per_batch"]))
    natural = {"fresh_c4": items(new_c4, WINDOW), **{f"fresh_{k}": items(rows, 512) for k, rows in docs.items()}}
    references = (Path(__file__), REPORT / "construction.json", REPORT / "plan.json", PREVIOUS / "plan.json",
                  PREVIOUS / "construction.json", PREVIOUS / "natural_confirmation/protocol.json", SPLIT / "plan.json",
                  Path("src/drydistill/eval_score.py"), Path(utility.__file__), Path(previous_iv.__file__))
    return {"physical_weight_solution": candidate, "teacher": {"path": original["teacher"], "files": original["teacher_files"]},
            "same_FFN_and_previous_weights": stock, "source_sha256": {str(f): sha256(f) for f in references},
            "new_c4": description, "new_languages": languages, "historical_diagnostic": diagnostic_note,
            "native_BF16_settings": utility.SETTINGS, "ordinary_natural_primary_gate": {"all_teacher_upper_pct_le": 2,
                    "base_difference_user_interpretation": "Paired effects from identical natural sample texts and exact same FFN body",
                    "no_score_based_retries": True}}, natural, diagnostic


@torch.inference_mode()
def run(args):
    OUT.mkdir(exist_ok=True)
    plan, natural, diagnostic = prepare()
    frozen = OUT / "protocol.json"
    if frozen.exists() and read(frozen) != plan:
        raise ValueError("The fixed RMS weight and paired fresh natural inputs changed")
    if not frozen.exists():
        save(frozen, plan)
    if args.action == "freeze":
        return
    nlls, rare = {}, {}
    for role, package in ((TEACHER, plan["teacher"]), (BASE, plan["same_FFN_and_previous_weights"]), (ARM, plan["physical_weight_solution"])):
        path = Path(package["path"])
        check_files(path, package["files"])
        if role == TEACHER:
            net = load_checkpoint(path, args.device)
        else:
            if role == BASE:
                install_link(WORK / BASE, path)
            net = model_for(args, role)
        if net.dtype != torch.bfloat16 or (role != TEACHER and sum(p.numel() for p in net.parameters()) != 1497373952):
            raise ValueError("The native sampled model changed physical budget or dtype")
        scores = {}
        for stage, docs in natural.items():
            scores[stage] = score_task(net, docs, utility.SETTINGS["logits_chunk"], True)
            print("RMS-response fresh natural BF16", role, stage, len(scores[stage]), flush=True)
        nlls[role] = scores
        positions = {}
        for name, (sequence, targets) in diagnostic.items():
            prompt = torch.tensor(sequence, device=args.device)[None, :]
            output = net(input_ids=prompt, use_cache=False).logits[0, :-1].float()
            for position, logical in targets:
                logits = output[position]
                positions[name, position, logical] = float(logits.logsumexp(-1) - logits[logical])
        rare[role] = positions
        del net
        gc.collect()
    summary, raw = [], []
    for kind, scores in nlls[ARM].items():
        for baseline in (TEACHER, BASE):
            comparison = nlls[baseline][kind]
            utility.check_rows(scores, comparison)
            _, change, lo, hi = relative(scores, comparison)
            summary.append({"cohort": kind, "reference": baseline, "documents": len(scores), "relative_pct": change,
                            "lower_pct": lo, "upper_pct": hi})
        raw.extend({"cohort": kind, "id": r["id"], "tokens": r["tokens"], "candidate_nll": r["nll"],
                     **{f"{role}_nll": nlls[role][kind][i]["nll"] for role in (TEACHER, BASE)}} for i,r in enumerate(scores))
    csv_save(OUT / "summary.csv", summary)
    csv_save(OUT / "per_document.csv", raw)
    csv_save(OUT / "historical_target_diagnostic.csv", [{"id":name,"position":i,"target":j,
             **{f"{role}_nll": values[name,i,j] for role, values in rare.items()}} for name,i,j in sorted(rare[ARM])])
    failures = {r["cohort"]:r["upper_pct"] for r in summary if r["reference"] == TEACHER and r["upper_pct"] > 2}
    decision = {"primary_natural_all_pass": not failures, "failures": failures, "protocol_sha256": sha256(frozen),
                 "natural_summary_sha256": sha256(OUT / "summary.csv"),
                 "historical_rare_targets_scored": len(rare[ARM]), "historical_geometric_likelihood_diagnostic_only": {
                     role:math.exp(-sum(values.values())/len(values)) for role, values in rare.items()}}
    save(OUT / "decision.json", decision)
    print("Weight-only RMS decision", decision, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    torch.set_float32_matmul_precision("highest")
    run(SimpleNamespace(**vars(parser.parse_args()), work=WORK, device="cuda:7"))
