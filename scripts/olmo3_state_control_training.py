"""Disjoint source-only state semantics fixtures for compact OLMo control flow."""

from scripts.olmo3_alternate_zone_transfer_programs import program


def contrast(name, args, family, prompt, code, rules, branches, inputs, answers):
    result = []
    for i, label in enumerate(("related", "inverse")):
        row = program(name, args, family, label, prompt.replace("{rule}", rules[i]),
                      code.replace("CHOOSE", branches[i]), inputs, answers[i])
        result.append(row | {"id": f"state-train-{name}-{label}", "pair": name, "mode": label})
    return result


def cases():
    rows = []
    rows += contrast("dial_interval_entry_marks", "moves, size, lower, upper", "previous_state",
        "A dial starts at zero. After each signed move set its value to (previous value + move) modulo size. "
        "The closed interval from lower to upper is inside. {rule} Report zero-based move indices in order.",
        '''
        value=0
        marks=[]
        for i, delta in enumerate(moves):
            before=value
            value=(value+delta)%size
            if CHOOSE:
                marks.append(i)
        return marks
        ''', ("Report a move when it lands inside and the dial was outside immediately before that move.",
              "Report every move landing inside regardless of where the dial was before it."),
        ("lower <= value <= upper and not lower <= before <= upper", "lower <= value <= upper"),
        [([3,1,3,-4,1],7,2,4),([],5,1,2),([0,1,1,2],6,0,1),([-1,-2,4],6,3,5),
         ([2,2,-1,6],6,1,3),([1,0,0,0],1,0,0),([5,1,2,-3],6,1,2),([-6,-5,3,2],8,2,4)],
        ([0,3],[0,1,3,4]))
    rows += contrast("cooling_beacon_event_steps", "readings, limit", "previous_state",
        "Energy starts at zero. At each reading, subtract one down to zero and then add the positive part of "
        "the reading. A value is hot only when strictly above limit. {rule} Report zero-based reading indices.",
        '''
        energy=0
        marks=[]
        for i, reading in enumerate(readings):
            old=energy
            energy=max(0,energy-1)+max(0,reading)
            if CHOOSE:
                marks.append(i)
        return marks
        ''', ("Report a transition into hot from not hot; compare to energy before either change.",
              "Report every hot reading, including subsequent hot readings in the same run."),
        ("energy > limit and old <= limit", "energy > limit"),
        [([4,0,0,0,4,0],2),([],0),([4,0,0],4),([1,1,1,1,-1,2],0),([2,1,-4,2,2],2),
         ([1,8,0,-2,0,0,1],3),([5,-2,0,0,8],1),([0,-1,-2],0)],([0,4],[0,1,4,5]))
    rows += contrast("signed_stage_band_visits", "changes, low, high", "previous_state",
        "Stage starts at zero. Add every signed change before checking the resulting stage. Inside means "
        "between low and high inclusive. {rule} Return the 0-based step indices in order.",
        '''
        stage=0
        result=[]
        for i, delta in enumerate(changes):
            before=stage
            stage+=delta
            if CHOOSE:
                result.append(i)
        return result
        ''', ("A step is reported only if it moves from outside into the band.",
              "A step is reported whenever its resulting stage is inside the band."),
        ("low <= stage <= high and not low <= before <= high", "low <= stage <= high"),
        [([2,2,-3,4,-4,1],1,3),([],0,0),([0,0,1,-1],0,0),([-1,-2,3],-3,-1),
         ([5,-4,1,-8,7],0,2),([3,3,-7],-5,-1),([7,9,-15,1],1,2),([-2,2,3,-5],-2,0)],
        ([0,2,4],[0,2,4,5]))
    rows += contrast("latest_narrow_throw_record", "steps, goal, radius", "latest_not_best",
        "A marker starts at zero. Add each signed step. After an addition, it qualifies if its distance from "
        "goal is at most radius. The initial marker never qualifies. {rule} Return its pair of zero-based index "
        "and position, or (-1,0) when no move qualifies.",
        '''
        position=0
        result=(-1,0)
        distance=radius+1
        for i, step in enumerate(steps):
            position+=step
            gap=abs(position-goal)
            if CHOOSE:
                distance=gap
                result=(i,position)
        return result
        ''', ("Choose the last qualifying move, even if some earlier qualifier was closer.",
              "Choose the qualifying move closest to the goal, breaking ties by taking the earliest."),
        ("gap <= radius", "gap <= radius and gap < distance"),
        [([2,-1,1,1],1,3),([],0,1),([10,-5],20,1),([0,0,0],0,0),([3,2,-3],2,2),
         ([-8,4,2,-1,5],-3,2),([5,-2,-1,2],4,2),([3,-3,3,-3],2,2)],((3,3),(1,1)))
    rows += contrast("latest_spinning_ticket_landings", "spins, size, goal, radius", "latest_not_best",
        "A cursor begins at position zero and wraps into positions 0 through size-1 after every signed turn. "
        "The distance used for judging a landing is ordinary abs(position-goal), not circular distance. "
        "Only landings no farther than radius qualify. {rule} Return (zero-based turn index, position) or (-1,0).",
        '''
        position=0
        answer=(-1,0)
        best=radius+1
        for i, spin in enumerate(spins):
            position=(position+spin)%size
            d=abs(position-goal)
            if CHOOSE:
                answer=(i,position)
                best=d
        return answer
        ''', ("Report the latest qualifier and overwrite any earlier record.",
              "Report the qualifier with least distance, retaining the earliest when tied."),
        ("d <= radius", "d <= radius and d < best"),
        [([2,1,4,-1,2],7,2,3),([],6,2,2),([1,1,1],9,7,1),([0,0,3,0],3,0,0),
         ([-3,9,-2,3],8,2,2),([2,2,2,2],4,1,1),([1,-1,3,-4],5,3,3),([2,3,-4,1],9,4,4)],
        ((4,1),(0,2)))
    rows += contrast("latest_soft_limit_calibration", "adjustments, target, radius", "latest_not_best",
        "Start a signed meter at zero. Each pair (adjustment, factor) adds their product before examining the new "
        "meter value. A step qualifies when abs(meter-target) is at most radius. {rule} Return (index, value), "
        "using a zero-based index and (-1,0) if no step qualifies.",
        '''
        meter=0
        record=(-1,0)
        best=radius+1
        for i, (change,factor) in enumerate(adjustments):
            meter+=change*factor
            gap=abs(meter-target)
            if CHOOSE:
                record=(i,meter)
                best=gap
        return record
        ''', ("Use the latest qualifying step.", "Use the qualifier with smallest gap and keep the earliest exact tie."),
        ("gap <= radius", "gap <= radius and gap < best"),
        [([(2,2),(-1,1),(1,0),(1,2)],3,2),([],1,1),([(0,3),(3,0)],0,0),([(2,-1),(-1,-2)],-3,1),
         ([(1,8),(1,-3),(-4,1)],2,3),([(-1,-1),(1,1),(3,-2)],4,2),([(3,2),(7,1)],20,1),
         ([(1,2),(1,-1),(1,2),(1,0)],2,1)],((3,5),(1,3)))
    rows += contrast("rotary_buzzer_notification", "moves, modulus, exact", "index_not_value",
        "Start a rotating pointer at zero. Process every signed move, taking the new position modulo modulus. "
        "A move qualifies exactly when its new position equals exact. {rule} Keep the original time order; "
        "do not count the initial location as a move.",
        '''
        position=0
        records=[]
        for i, delta in enumerate(moves):
            position=(position+delta)%modulus
            if position==exact:
                records.append(CHOOSE)
        return records
        ''', ("Return zero-based move indices of all qualifiers.", "Return actual pointer positions for all qualifiers."),
        ("i", "position"), [([2,3,-3,1,4],5,2),([],5,0),([0,0,1],5,0),([-1,0,2,-2],5,4),
        ([5,2,3,1],5,1),([6],3,0),([1,2,3],7,0),([-5,0,5],2,1)],([0,2,4],[2,2,2]))
    rows += contrast("rejected_travel_step_log", "moves, low, high", "unconditional_progress",
        "Start position at zero. At each signed move calculate prospective = position + move. "
        "Write its zero-based index if prospective is in the inclusive interval from low to high. {rule} "
        "Return all written indices in their scan order.",
        '''
        position=0
        marks=[]
        for i, move in enumerate(moves):
            candidate=position+move
            accepted=low<=candidate<=high
            if accepted:
                marks.append(i)
            if CHOOSE:
                position=candidate
        return marks
        ''', ("Even a move outside the interval updates position to prospective.",
              "A move outside the interval is rejected and leaves the position unchanged."),
        ("True", "accepted"), [([4,-3,1,2,-3],0,2),([],0,2),([3,1,-2],0,1),([-1,-1,3],0,1),
        ([1,1,1,-2],0,1),([2,-1,1,0],1,2),([0,2,-2,0],0,0),([-4,-2,3,1],-3,-1)],
        ([1,2,4],[2]))
    return rows
