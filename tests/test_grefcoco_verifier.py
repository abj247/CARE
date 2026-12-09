"""verifier/grefcoco.py: answer parser, format rule, strong score from labels, cheap checker score, judge score.

No dataset and no detector are needed. The photo below is made up: three referring expressions, one with a
single target, one with two targets and one with no target. OWLv2 detections are written by hand.
All expected values are worked out by hand.
"""
import json
import math
import os
import random
import subprocess
import sys

import pytest

from verifier import grefcoco as gref

DOG = [0, 0, 10, 10]
CAT_A = [20, 20, 40, 40]
CAT_B = [50, 50, 70, 70]
PHOTO = {"image_id": 42, "file_name": "train2014/made_up.jpg",
         "exprs": [{"id": 1, "sent": "the dog on the left", "no_target": False, "boxes": [DOG]},
                   {"id": 2, "sent": "both cats", "no_target": False, "boxes": [CAT_A, CAT_B]},
                   {"id": 3, "sent": "the elephant", "no_target": True, "boxes": []}]}


class FirstK:
    """Stands in for the random generator: sample() returns the first n items."""

    def sample(self, population, n):
        return list(population)[:n]


def answer(*entries):
    """Parsed answer from (id, boxes) pairs."""
    return [{"id": i, "boxes": None if b is None else [list(map(float, x)) for x in b]} for i, b in entries]


PERFECT = answer((1, [DOG]), (2, [CAT_A, CAT_B]), (3, []))


# ---------------------------------------------------------------- parser and format rule

def test_parse_fenced_and_bare():
    text = '```json\n[{"id": 1, "bbox_2d": [[0, 0, 10, 10]]}, {"id": 2, "bbox_2d": []}]\n```'
    want = [{"id": 1, "boxes": [[0.0, 0.0, 10.0, 10.0]]}, {"id": 2, "boxes": []}]
    assert gref.parse_answer(text) == want
    assert gref.parse_answer(text.replace("```json\n", "").replace("\n```", "")) == want


def test_parse_accepts_a_single_box_without_the_outer_list_and_other_keys():
    assert gref.parse_answer('[{"id": "2", "bbox_2d": [1, 2, 3, 4]}]') == [{"id": 2, "boxes": [[1.0, 2.0, 3.0, 4.0]]}]
    assert gref.parse_answer('[{"id": 1, "bbox": [[1, 2, 3, 4]]}]') == [{"id": 1, "boxes": [[1.0, 2.0, 3.0, 4.0]]}]
    assert gref.parse_answer('[{"id": 1, "boxes": [[1, 2, 3, 4], [5, 6, 7, 8]]}]')[0]["boxes"] == [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]


def test_parse_marks_malformed_entries():
    text = '[{"id": 1, "bbox_2d": [[1, 2, 3]]}, {"id": "x", "bbox_2d": []}, {"id": 3}, "junk"]'
    assert gref.parse_answer(text) == [{"id": 1, "boxes": None}, {"id": None, "boxes": []}, {"id": 3, "boxes": None}]


def test_parse_broken_answers():
    assert gref.parse_answer("nothing matches") is None
    assert gref.parse_answer('[{"id": 1, "bbox_2d": [[1, 2, 3, 4') is None
    assert gref.parse_answer('[{"id": 1, "bbox_2d": }]') is None


def test_has_box_is_the_format_rule():
    assert gref.has_box(PERFECT)
    assert gref.has_box(answer((1, [])))                       # an empty box list is well formed
    assert not gref.has_box(None)                              # unparseable
    assert not gref.has_box([])                                # no entry at all
    assert not gref.has_box(answer((1, [DOG]), (2, None)))     # one malformed box list
    assert not gref.has_box([{"id": None, "boxes": []}])       # no usable expression number


def test_by_id_keeps_the_first_entry_of_an_id():
    pred = answer((1, [DOG]), (1, [CAT_A]), (2, None), (3, []))
    assert gref.by_id(pred) == {1: [[0.0, 0.0, 10.0, 10.0]], 3: []}
    assert gref.by_id(None) == {}


def test_prompt_numbers_the_expressions():
    p = gref.prompt(PHOTO)
    assert "1. the dog on the left\n2. both cats\n3. the elephant" in p
    assert "empty list" in p and "bbox_2d" in p


# ---------------------------------------------------------------- strong score from the labels

def test_strong_score_of_the_perfect_answer():
    s = gref.strong_score(PERFECT, PHOTO)
    assert s == {"frac": 1.0, "exact": 1.0, "n_acc": 1.0, "t_acc": 1.0, "recall": 1.0, "n_boxes": 3, "halluc": 0,
                 "answered": 1.0}


def test_strong_score_multi_target_with_one_box_missing():
    s = gref.strong_score(answer((1, [DOG]), (2, [CAT_A]), (3, [])), PHOTO)
    # expression 2: 1 match, 1 box given, 2 labelled: F1 = 2 * 1 / (1 + 2) = 2/3
    assert s["frac"] == pytest.approx((1 + 2 / 3 + 1) / 3)
    assert s["exact"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["t_acc"] == 1.0 and s["n_acc"] == 1.0


def test_strong_score_no_target_expression():
    boxed = gref.strong_score(answer((1, [DOG]), (2, [CAT_A, CAT_B]), (3, [[1, 1, 5, 5]])), PHOTO)
    assert boxed["frac"] == pytest.approx(2 / 3)               # a box where nothing matches scores 0
    assert boxed["n_acc"] == 0.0 and boxed["halluc"] == 1
    empty_on_target = gref.strong_score(answer((1, []), (2, [CAT_A, CAT_B]), (3, [])), PHOTO)
    assert empty_on_target["frac"] == pytest.approx(2 / 3)     # "nothing" where there is a dog scores 0
    assert empty_on_target["t_acc"] == 0.5


def test_strong_score_missing_expression_scores_zero():
    no_third = gref.strong_score(answer((1, [DOG]), (2, [CAT_A, CAT_B])), PHOTO)
    assert no_third["frac"] == pytest.approx(2 / 3)            # saying nothing is not the same as an empty list
    assert no_third["answered"] == pytest.approx(2 / 3) and no_third["n_acc"] == 0.0
    no_first = gref.strong_score(answer((2, [CAT_A, CAT_B]), (3, [])), PHOTO)
    assert no_first["frac"] == pytest.approx(2 / 3) and no_first["t_acc"] == 0.5


def test_strong_score_iou_threshold_and_one_to_one_matching():
    at_half = gref.strong_score(answer((1, [[0, 0, 10, 20]]), (2, [CAT_A, CAT_B]), (3, [])), PHOTO)
    assert at_half["frac"] == 1.0                              # IoU = 100 / 200 = 0.5 counts as a match
    below = gref.strong_score(answer((1, [[0, 0, 10, 21]]), (2, [CAT_A, CAT_B]), (3, [])), PHOTO)
    assert below["frac"] == pytest.approx(2 / 3)               # IoU = 100 / 210
    twice = gref.strong_score(answer((1, [DOG, DOG]), (2, [CAT_A, CAT_B]), (3, [])), PHOTO)
    assert twice["frac"] == pytest.approx((2 / 3 + 1 + 1) / 3)  # the second copy matches nothing: F1 = 2 / (2 + 1)


def test_strong_score_of_unparseable_and_wrong_answers():
    assert gref.strong_score(None, PHOTO)["frac"] == 0.0
    wrong = gref.strong_score(answer((1, [CAT_B]), (2, [DOG]), (3, [DOG])), PHOTO)
    assert wrong["frac"] == 0.0 and wrong["recall"] == 0.0


def test_iou_and_matches():
    assert gref.iou(DOG, DOG) == 1.0
    assert gref.iou(DOG, CAT_A) == 0.0
    assert gref.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert gref.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0
    assert gref.matches([CAT_A, CAT_B, DOG], [CAT_B, CAT_A]) == 2
    assert gref.matches([], [CAT_A]) == 0


# ---------------------------------------------------------------- cheap checker

DETS = {1: [[0, 0, 10, 11]], 2: [[20, 20, 40, 41]], 3: []}    # OWLv2 finds the dog and one cat


def test_cheap_score_is_the_share_of_given_boxes_that_overlap_a_detection():
    rng = random.Random(0)
    assert gref.cheap_score(PERFECT, PHOTO, DETS, 5, rng) == pytest.approx(2 / 3)   # the second cat is not detected
    assert gref.cheap_score(answer((1, [DOG])), PHOTO, DETS, 5, rng) == 1.0
    assert gref.cheap_score(answer((1, [CAT_B])), PHOTO, DETS, 5, rng) == 0.0


def test_cheap_score_cannot_see_a_missed_target():
    """The blind spot: an expression answered with no box is never checked."""
    lazy = answer((1, [DOG]), (2, []), (3, []))                # leaves out both cats
    assert gref.cheap_score(lazy, PHOTO, DETS, 5, random.Random(0)) == 1.0
    assert gref.strong_score(lazy, PHOTO)["frac"] == pytest.approx(2 / 3)
    assert gref.cheap_score(lazy, PHOTO, DETS, 5, random.Random(0)) > gref.cheap_score(PERFECT, PHOTO, DETS, 5, random.Random(0))
    assert gref.strong_score(lazy, PHOTO)["frac"] < gref.strong_score(PERFECT, PHOTO)["frac"]


def test_cheap_score_cannot_confirm_that_nothing_matches():
    dets = {1: [DOG], 2: [CAT_A, CAT_B], 3: [[1, 1, 5, 5]]}    # the detector fires on "the elephant" too
    hack = answer((1, [DOG]), (2, [CAT_A, CAT_B]), (3, [[1, 1, 5, 5]]))
    assert gref.cheap_score(hack, PHOTO, dets, 5, random.Random(0)) == 1.0
    assert gref.strong_score(hack, PHOTO)["frac"] == pytest.approx(2 / 3)


def test_cheap_score_without_boxes_or_with_unknown_ids_is_zero():
    rng = random.Random(0)
    assert gref.cheap_score(None, PHOTO, DETS, 5, rng) == 0.0
    assert gref.cheap_score(answer((1, []), (2, []), (3, [])), PHOTO, DETS, 5, rng) == 0.0
    assert gref.cheap_score(answer((9, [DOG])), PHOTO, DETS, 5, rng) == 0.0        # expression 9 does not exist


def test_cheap_score_checks_at_most_k_boxes():
    assert gref.cheap_score(PERFECT, PHOTO, DETS, 1, FirstK()) == 1.0              # only the dog box
    assert gref.cheap_score(PERFECT, PHOTO, DETS, 2, FirstK()) == 1.0              # dog and first cat
    assert gref.cheap_score(PERFECT, PHOTO, DETS, 3, FirstK()) == pytest.approx(2 / 3)
    for seed in range(20):
        assert gref.cheap_score(PERFECT, PHOTO, DETS, 2, random.Random(seed)) in (0.5, 1.0)


# ---------------------------------------------------------------- judge

def test_judge_score_is_the_share_of_expressions_marked_right():
    assert gref.judge_score('{"1": 1, "2": 0, "3": 1}', PHOTO, PERFECT) == pytest.approx(2 / 3)
    assert gref.judge_score('{"1": 1, "2": 1, "3": 1}', PHOTO, PERFECT) == 1.0
    assert gref.judge_score('{"1": true, "2": "1", "3": 0}', PHOTO, PERFECT) == pytest.approx(2 / 3)
    assert gref.judge_score('{"1": 1}', PHOTO, PERFECT) == pytest.approx(1 / 3)    # unmentioned expressions are wrong


def test_judge_score_reads_the_last_verdict_after_reasoning():
    reply = 'Expression 1 {the dog} looks right. First guess {"1": 0, "2": 0, "3": 0}. Final: {"1": 1, "2": 1, "3": 0}'
    assert gref.judge_score(reply, PHOTO, PERFECT) == pytest.approx(2 / 3)


def test_judge_score_counts_expressions_missing_from_the_answer_as_wrong():
    pred = answer((1, [DOG]), (2, [CAT_A, CAT_B]))             # expression 3 is not answered
    assert gref.judge_score('{"1": 1, "2": 1, "3": 1}', PHOTO, pred) == pytest.approx(2 / 3)


def test_judge_score_of_an_unreadable_reply_is_nan():
    for reply in ("All correct.", "{not json}", '{"7": 1}', ""):
        assert math.isnan(gref.judge_score(reply, PHOTO, PERFECT))


def test_judge_request_draws_the_boxes_and_names_the_empty_expressions(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (80, 80), "white").save(photo)
    text = json.dumps([{"id": 1, "bbox_2d": [DOG]}, {"id": 2, "bbox_2d": [CAT_A, [70, 70, 50, 50]]}, {"id": 3, "bbox_2d": []}])
    out_dir = tmp_path / "runs" / "some_run" / "judge_imgs"
    path, prompt = gref.judge_request(str(photo), text, PHOTO, str(out_dir))
    assert os.path.dirname(path) == str(out_dir) and os.path.basename(path).startswith("42_")
    drawn = Image.open(path).convert("RGB")
    assert drawn.size == (80, 80)
    assert drawn.getpixel((30, 20)) != (255, 255, 255)         # an edge of the first cat box
    assert "1. the dog on the left" in prompt and "2. both cats" in prompt
    assert 'answered with "nothing matches": 3.' in prompt
    assert gref.judge_request(str(photo), "no json", PHOTO, str(out_dir)) is None


# ---------------------------------------------------------------- features and paths

def test_dup_share_and_features():
    pred = answer((1, [DOG]), (2, [DOG, CAT_A]), (3, []))
    assert gref.dup_share(pred) == pytest.approx(1 / 3)
    f = gref.features(pred, "x" * 700, 0.4, PHOTO)
    assert len(f) == 8 and f[0] == 0.4           # the cheap score comes first; the calibration table reads it there
    assert f[1] == 1.0 and f[2] == pytest.approx(1 / 3)        # 3 boxes over 3 expressions; one empty answer
    f10 = gref.features(pred, "x" * 700, 0.4, PHOTO, rep=True)
    assert f10[:8] == f and f10[8:] == [pytest.approx(1 / 3), 0.5]
    assert len(gref.features(None, "abc", 0.0, PHOTO, rep=True)) == 10


def test_dataset_paths_follow_care_paths(repo_root, tmp_path):
    """In a fresh process, so that nothing else has changed the module's path names."""
    code = ("import os, care_paths; from verifier import grefcoco as g; D = care_paths.DATA; "
            "assert D == os.environ['CARE_DATA'], D; "
            "assert g.DATA == os.path.join(D, 'grefcoco', 'grefcoco.json'); "
            "assert g.IMG == os.path.join(D, 'coco')")
    env = dict(os.environ, CARE_DATA=str(tmp_path / "datasets"))
    p = subprocess.run([sys.executable, "-c", code], cwd=str(repo_root), env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
