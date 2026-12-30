"""Check the list of names, the bonus in the search and careful mode (day 3)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from beam import Beam, Weights
from name_list import choose_names, count_words
from ngram import LETTERS
from protect import careful, heard_words, name_errors


def sound(steps):
    """Log probabilities from a list of steps, each {letter: probability}; the rest goes to blank ("_")."""
    p = np.full((len(steps), len(LETTERS) + 1), 1e-8)
    for row, step in zip(p, steps):
        for letter, value in step.items():
            row[0 if letter == "_" else LETTERS.index(letter) + 1] = value
        row[0] = max(row[0], 1 - sum(step.values()))
    return np.log(p)


def test_names_are_words_with_a_capital_inside_a_sentence():
    capital, small = count_words("Өнөөдөр манай Дорж, Бат-Эрдэнэ хоёр ирлээ. Маргааш нар гарна гэж Дорж хэлэв. Миний дорж АНУ руу")
    assert capital == {"дорж": 2, "бат": 1, "эрдэнэ": 1}  # not the first word of a sentence and not АНУ
    assert small["дорж"] == 1 and small["манай"] == 1
    assert choose_names({"туяа": 9, "наран": 9, "ховор": 4}, {"туяа": 1, "наран": 5, "ховор": 0}) == ["туяа"]


def test_bonus_changes_the_winner_only_for_names():
    p = sound([{"б": 1}, {"а": 0.6, "о": 0.4}, {"т": 1}, {" ": 1}, {"у": 1}])
    best = lambda bonus, names: Beam(Weights(name=bonus), names=names)(p)[0][0]
    assert best(0, {"бот"}) == "бат у" and best(1, {"бот"}) == "бот у" and best(1, {"дорж"}) == "бат у"
    text, points, total = Beam(Weights(name=1), names={"бот"})(p)[0]
    assert np.isclose(total - points, 1)


def test_how_sure_mms_was():
    p = sound([{"б": 0.9}, {"б": 0.95}, {"а": 0.7}, {}, {"а": 0.8}, {" ": 1}, {"у": 0.99}])
    assert [(w, round(s, 2)) for w, s in heard_words(p)] == [("баа", 0.7), ("у", 0.99)]


def test_careful_mode_keeps_only_sure_words():
    heard = [("би", 0.99), ("доржиг", 0.95), ("харсан", 0.5)]
    assert careful("би дорж хараад", heard, 0.9) == "би доржиг хараад"
    assert careful("би дорж хараад", heard, None) == "би дорж хараад"
    assert careful("би дорж байна уу", [("би", 0.99), ("доржиг", 0.95), ("байна", 0.9)], 0.9) == "би доржиг байна уу"  # an extra word stays


def test_fixed_and_broken_names():
    base, new = [("дорж", "дор"), ("би", "би"), ("явна", None)], [("дорж", "дорж"), ("би", "бид"), ("явна", None)]
    row = name_errors(new, base, [True, False, False])
    assert (row["names: fixed"], row["names: % wrong"], row["other: broken"], row["other: % wrong"]) == (1, 0, 1, 100)
