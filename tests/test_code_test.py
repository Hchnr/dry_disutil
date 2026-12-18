import os
import pytest
from drydistill.code_test import check

pytestmark = pytest.mark.skipif(os.geteuid() != 0, reason="requires a disposable Linux chroot")


def test_isolate():
    assert check("from math import sqrt\ndef f(x):return sqrt(x)", ["assert f(16)==4"]) == "pass"
    assert check("def f(x):return 0", ["assert f(16)==4"]) == "wrong"
    assert check("def f(\n", ["assert False"]) == "syntax"
    assert check("import os\nassert os.getuid()==65534", ["assert True"]) == "pass"
    assert check("open('new-file','w')", ["assert True"]) == "exception"
