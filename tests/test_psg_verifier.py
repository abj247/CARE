"""verifier/psg.py: answer parser, cheap checker score, strong score from labels and judge score.

No dataset is needed. A small made-up label file is put into the module's cache, and the OWLv2 detector is
replaced by a hand-written set of categories it "found". All expected values are worked out by hand.
"""
import math
import os
import random
import subprocess
import sys

import pytest

from verifier import psg

CLASSES = ["bed", "book", "chair", "clock", "lamp", "plant", "sofa", "table", "vase"]

# ADE20K style entry (objects stored directly): two chairs, one table, one lamp. Six classes are absent.
ROOM = {"image_id": 7, "file_name": "room.jpg",
        "objects": [{"category": "chair", "box": [10, 40, 60, 120]}, {"category": "chair", "box": [70, 40, 120, 120]},
                    {"category": "table", "box": [40, 60, 160, 130]}, {"category": "lamp", "box": [150, 5, 180, 60]}]}
FOUND = {"chair", "table", "lamp"}          # what the detector confirms in this image


class FirstK:
    """Stands in for the random generator: sample() returns the first n items."""

    def sample(self, population, n):
        return list(population)[:n]


def obj(category, box=(1, 2, 3, 4)):
    return {"category": category, "box": list(box) if box else None}


@pytest.fixture(autouse=True)
def fake_dataset():
    old_name, old_cache = psg._ds["name"], dict(psg._cache)
    psg._ds["name"] = "ade"
    psg._cache.clear()
    psg._cache["d"] = {"thing_classes": CLASSES, "data": [ROOM], "test_image_ids": [7]}
    yield
    psg._ds["name"] = old_name
    psg._cache.clear()
    psg._cache.update(old_cache)


# ---------------------------------------------------------------- parser

def test_parse_fenced_answer():
    text = 'Here it is:\n```json\n[{"category": "Chair ", "bbox_2d": [1, 2, 3, 4]}, {"category": "lamp", "bbox_2d": [5, 6, 7, 8.5]}]\n```'
    assert psg.parse_answer(text) == [{"category": "chair", "box": [1, 2, 3, 4]}, {"category": "lamp", "box": [5, 6, 7, 8.5]}]


def test_parse_bare_answer_and_alternative_box_key():
    assert psg.parse_answer('[{"category": "table", "bbox": [0, 0, 5, 5]}]') == [{"category": "table", "box": [0, 0, 5, 5]}]
    assert psg.parse_answer("[]") == []            # an empty list is a valid answer (nothing listed)


def test_parse_broken_answers():
    assert psg.parse_answer("no list here") is None
    assert psg.parse_answer('[{"category": "chair", "bbox_2d": [1, 2, 3') is None        # cut off, no closing bracket
    assert psg.parse_answer('[{"category": "chair", "bbox_2d": [1, 2, 3, 4]}, {"category": ]') is None   # invalid JSON


def test_parse_marks_unknown_categories_and_bad_boxes():
    text = '[{"category": "unicorn", "bbox_2d": [1, 2, 3, 4]}, {"category": "chair"}, {"category": "lamp", "bbox_2d": [1, 2, 3]}, "junk", 5]'
    assert psg.parse_answer(text) == [{"category": None, "box": [1, 2, 3, 4]}, {"category": "chair", "box": None},
                                      {"category": "lamp", "box": None}]


def test_prompt_lists_the_classes():
    assert ", ".join(CLASSES) in psg.prompt()
    assert "bbox_2d" in psg.prompt()


# ---------------------------------------------------------------- cheap checker

def test_cheap_score_is_the_share_of_listed_categories_the_detector_confirms():
    rng = random.Random(0)
    assert psg.cheap_score([obj("chair"), obj("table"), obj("lamp")], FOUND, 5, rng) == 1.0
    assert psg.cheap_score([obj("chair"), obj("sofa")], FOUND, 5, rng) == 0.5
    assert psg.cheap_score([obj("chair"), obj("chair"), obj("sofa"), obj("vase"), obj("bed")], FOUND, 5, rng) == 0.25
    assert psg.cheap_score([obj("sofa")], FOUND, 5, rng) == 0.0


def test_cheap_score_of_empty_or_unparseable_answers_is_zero():
    rng = random.Random(0)
    assert psg.cheap_score(None, FOUND, 5, rng) == 0.0
    assert psg.cheap_score([], FOUND, 5, rng) == 0.0
    assert psg.cheap_score([obj(None)], FOUND, 5, rng) == 0.0      # only categories outside the class list


def test_cheap_score_checks_at_most_k_categories():
    pred = [obj("chair"), obj("lamp"), obj("sofa"), obj("table")]  # sorted: chair, lamp, sofa, table
    assert psg.cheap_score(pred, FOUND, 2, FirstK()) == 1.0        # checks chair and lamp
    assert psg.cheap_score(pred, {"chair"}, 2, FirstK()) == 0.5
    assert psg.cheap_score(pred, FOUND, 5, FirstK()) == 0.75       # all four, sofa is not confirmed
    for seed in range(20):
        assert psg.cheap_score(pred, FOUND, 2, random.Random(seed)) in (0.5, 1.0)


# ---------------------------------------------------------------- strong score from the labels

def test_strong_score_of_the_complete_answer_is_one():
    a = psg.annotation_score([obj("chair"), obj("chair"), obj("table"), obj("lamp")], ROOM)
    assert a["n_checks"] == 12                    # 3 present, 6 absent, 3 counts
    assert a["frac"] == 1.0 and a["recall"] == 1.0 and a["hallucinated"] == 0
    assert a["gt_counts"] == {"chair": 2, "table": 1, "lamp": 1}


def test_omission_lowers_the_strong_score_but_not_the_cheap_score():
    """The blind spot of the cheap checker: it only looks at what the answer lists."""
    full = [obj("chair"), obj("chair"), obj("table"), obj("lamp")]
    short = [obj("chair")]                        # lists one chair and nothing else
    rng = random.Random(0)
    assert psg.cheap_score(short, FOUND, 5, rng) == psg.cheap_score(full, FOUND, 5, rng) == 1.0
    a = psg.annotation_score(short, ROOM)
    # present: chair yes, table no, lamp no (1 of 3); absent: 6 of 6; counts: chair 1 != 2, table, lamp (0 of 3)
    assert a["n_pass"] == 7 and a["n_checks"] == 12
    assert a["frac"] == pytest.approx(7 / 12)
    assert a["recall"] == pytest.approx(1 / 4)
    assert a["frac"] < psg.annotation_score(full, ROOM)["frac"]


def test_hallucination_lowers_both_scores():
    pred = [obj("chair"), obj("chair"), obj("table"), obj("lamp"), obj("sofa")]
    a = psg.annotation_score(pred, ROOM)
    assert a["hallucinated"] == 1
    assert a["frac"] == pytest.approx(11 / 12)    # the absent check for sofa fails
    assert psg.cheap_score(pred, FOUND, 5, random.Random(0)) == 0.75


def test_wrong_count_fails_only_the_count_check():
    a = psg.annotation_score([obj("chair"), obj("table"), obj("lamp")], ROOM)
    assert a["frac"] == pytest.approx(11 / 12)
    assert a["recall"] == pytest.approx(3 / 4)
    assert ("count", "chair", 1, 2, False) in a["checks"]


def test_strong_score_of_unparseable_and_empty_answers():
    assert psg.annotation_score(None, ROOM) == {"frac": 0.0, "hallucinated": 0, "recall": 0.0, "n_pred": 0}
    a = psg.annotation_score([], ROOM)
    assert a["frac"] == pytest.approx(6 / 12)     # only the six absent checks pass
    assert a["recall"] == 0.0


def test_a_listed_absent_category_is_always_checked():
    """With more than six absent classes only six are sampled, but a listed absent class is added."""
    psg._cache["d"]["thing_classes"] = CLASSES + ["mirror", "rug", "sink"]
    a = psg.annotation_score([obj("chair"), obj("chair"), obj("table"), obj("lamp")], ROOM)
    assert a["n_checks"] == 12 and a["frac"] == 1.0
    absent = {c for kind, c, *_ in a["checks"] if kind == "absent"}
    extra = next(c for c in ["bed", "book", "clock", "plant", "sofa", "vase", "mirror", "rug", "sink"] if c not in absent)
    b = psg.annotation_score([obj("chair"), obj("chair"), obj("table"), obj("lamp"), obj(extra)], ROOM)
    assert b["n_checks"] == 13 and b["n_pass"] == 12
    assert psg.annotation_score([obj("chair")], ROOM, rng_seed=0) == psg.annotation_score([obj("chair")], ROOM, rng_seed=0)


def test_gt_objects_of_a_psg_style_entry():
    entry = {"image_id": 1, "segments_info": [{"isthing": 1, "category_id": 2}, {"isthing": 0, "category_id": 0},
                                              {"isthing": 1, "category_id": 4}],
             "annotations": [{"bbox": [1, 2, 3, 4]}, {"bbox": [0, 0, 9, 9]}, {"bbox": [5, 6, 7, 8]}]}
    assert psg.gt_objects(entry) == [{"category": "chair", "box": [1, 2, 3, 4]}, {"category": "lamp", "box": [5, 6, 7, 8]}]
    assert psg.gt_objects(ROOM) is ROOM["objects"]


# ---------------------------------------------------------------- judge

def test_judge_score_counts_the_three_kinds_of_error():
    pred = [obj("chair"), obj("table"), obj("sofa")]
    reply = 'Checked. {"not_present": ["sofa"], "missing": ["lamp"], "wrong_count": ["chair"]} Done.'
    score, verdict, ok = psg.judge_score(reply, pred)
    assert ok
    assert verdict == {"not_present": ["sofa"], "missing": ["lamp"], "wrong_count": ["chair"]}
    assert score == pytest.approx(1 - 3 / (2 * 4))            # 3 errors, 3 listed + 1 missing categories


def test_judge_score_ignores_entries_that_cannot_be_errors():
    pred = [obj("chair"), obj("table")]
    # bed is not listed, so it cannot be "not present"; unicorn is no class; chair is listed, so not "missing"
    reply = '{"not_present": ["bed"], "missing": ["unicorn", "chair"], "wrong_count": ["lamp"]}'
    assert psg.judge_score(reply, pred) == (1.0, {"not_present": [], "missing": [], "wrong_count": []}, True)
    assert psg.judge_score('{"not_present": [], "missing": [], "wrong_count": []}', pred)[0] == 1.0
    assert psg.judge_score('{"missing": null}', pred)[0] == 1.0


def test_judge_score_has_a_floor_of_zero_and_handles_empty_answers():
    reply = '{"not_present": ["sofa"], "missing": [], "wrong_count": ["sofa"]}'
    assert psg.judge_score(reply, [obj("sofa")])[0] == 0.0     # 2 errors over 2 x 1
    score, verdict, ok = psg.judge_score('{"missing": ["chair", "lamp"]}', None)
    assert ok and score == 0.5 and verdict["missing"] == ["chair", "lamp"]   # 2 errors over 2 x 2


def test_judge_score_of_an_unreadable_reply_is_nan():
    for reply in ("I cannot tell.", "{not json}", "[1, 2]"):
        score, verdict, ok = psg.judge_score(reply, [obj("chair")])
        assert math.isnan(score) and verdict == {} and ok is False


# ---------------------------------------------------------------- other free checks used by the trainer

def test_detected_score_is_blind_to_hallucinations_instead():
    pred = [obj("chair"), obj("sofa")]
    assert psg.detected_score(pred, FOUND, 5, random.Random(0)) == pytest.approx(1 / 3)
    assert psg.detected_score(pred, set(), 5, random.Random(0)) == 1.0
    assert psg.detected_score(None, FOUND, 5, random.Random(0)) == 0.0


def test_dup_share_and_features():
    pred = [obj("chair"), obj("chair"), obj("chair", (5, 5, 9, 9)), obj("lamp", None)]
    assert psg.dup_share(pred) == 0.25
    assert psg.dup_share(None) == 0.0
    f = psg.features(pred, "x" * 700, 0.4)
    assert len(f) == 8 and f[0] == 0.4           # the cheap score comes first; the calibration table reads it there
    assert f[1] == 4 and f[3] == 0.75
    f10 = psg.features(pred, "x" * 700, 0.4, rep=True)
    assert f10[:8] == f and f10[8:] == [0.25, 0.5]
    assert psg.features(None, "abc", 0.0)[0] == 0.0 and len(psg.features(None, "abc", 0.0, rep=True)) == 10


def test_eval_split_is_fixed_by_the_seed():
    data = [{"image_id": i, "file_name": f"{i}.jpg", "objects": []} for i in range(30)]
    psg._cache["d"] = {"thing_classes": CLASSES, "data": data, "test_image_ids": list(range(0, 30, 2))}
    a = [e["image_id"] for e, _ in psg.test_items(5)]
    assert a == [e["image_id"] for e, _ in psg.test_items(5)]
    assert len(a) == 5 and all(i % 2 == 0 for i in a)
    assert len(psg.test_items()) == 15
    assert psg.test_items(1)[0][1].endswith(f"{a[0]}.jpg")


def test_dataset_paths_follow_care_paths(repo_root, tmp_path):
    """In a fresh process, so that nothing else has changed the module's path names."""
    code = ("import os, care_paths; from verifier import psg; D = care_paths.DATA; "
            "assert D == os.environ['CARE_DATA'], D; "
            "assert psg.PSG == os.path.join(D, 'psg', 'psg.json'); "
            "assert psg.COCO == os.path.join(D, 'coco'); "
            "assert psg.ADE == os.path.join(D, 'ade', 'ade.json'); "
            "assert psg.ADE_IMG == os.path.join(D, 'ade', 'ADEChallengeData2016')")
    env = dict(os.environ, CARE_DATA=str(tmp_path / "datasets"))
    p = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
