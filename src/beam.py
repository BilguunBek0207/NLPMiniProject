"""CTC beam search, written from scratch: find the best sentences, using the sound and a language model together.

    score(sentence) = log P(sentence | sound) + alpha * log P(sentence | language model) + beta * length

Greedy decoding takes the best letter in every 20 ms step and never looks back. Beam search keeps many
beginnings of sentences alive, so a language model can still rescue a letter that was only second best.
P(sentence | sound) adds up all ways to spread the letters over time. For this, CTC needs two numbers
per beginning: the probability that it ends with "blank", and that it ends with a letter.
"""
from dataclasses import dataclass
from math import exp, inf, log1p

from ngram import LETTERS

MIN_LETTER = -7.0  # letters with a lower log probability are not tried in this step


@dataclass(frozen=True)
class Weights:
    char: float = 0.0  # alpha for the letter n-gram
    word: float = 0.0  # alpha for the word n-gram
    length: float = 0.0  # beta, for every complete word
    name: float = 0.0  # bonus for every complete word in the list of names
    neural: float = 0.0  # alpha for the neural letter model (LSTM)


def add(a, b):
    """log(e^a + e^b)"""
    if a < b:
        a, b = b, a
    return a if b == -inf else a + log1p(exp(b - a))


def greedy(probabilities):
    """Best letter in every step, then remove repeats and blanks."""
    best = probabilities.argmax(1)
    return " ".join("".join(LETTERS[b - 1] for i, b in enumerate(best) if b and (i == 0 or b != best[i - 1])).split())


class Beam:
    def __init__(self, weights=Weights(), char=None, word=None, width=50, names=frozenset(), neural=None):
        self.weights, self.char, self.word, self.width, self.names, self.neural = weights, char, word, width, names, neural

    def grow(self, text, state, letter):
        """Language model points after adding one letter. state = (points, letter context, word context)."""
        points, char_context, word_context = state
        if self.char:
            value, char_context = self.char.next(char_context, letter)
            points += self.weights.char * value
        if self.neural:  # the LSTM has already looked at `text`
            points += self.weights.neural * self.neural.next[text][self.neural.column[letter]]
        if letter == " ":  # a word is complete
            points += self.weights.length
            if self.names and text[text.rfind(" ") + 1 :] in self.names:
                points += self.weights.name
            if self.word:
                value, word_context = self.word.next(word_context, text[text.rfind(" ") + 1 :])
                points += self.weights.word * value
        return points, char_context, word_context

    def __call__(self, probabilities):
        """Returns a list of (sentence, log P(sentence | sound), total score), best first."""
        states = {"": (0.0, self.char.start() if self.char else 0, self.word.start() if self.word else 0)}
        beam = {"": (0.0, -inf)}  # beginning: (ends with blank, ends with a letter)
        if self.neural:
            self.neural.reset()
        for step in probabilities.tolist():
            if self.neural:  # all new beginnings of this step together, in one call to the graphics card
                self.neural.prepare(beam)
            letters = [(LETTERS[i - 1], p) for i, p in enumerate(step) if i and p > MIN_LETTER]
            blank, by_letter, new = step[0], dict(zip(LETTERS, step[1:])), {}
            for text, (b, l) in beam.items():
                both, last = add(b, l), text[-1:]
                old = new.get(text, (-inf, -inf))  # nothing new, or the last letter goes on
                new[text] = add(old[0], both + blank), add(old[1], l + by_letter[last]) if last else -inf
                for letter, p in letters:
                    if letter == " " and last in ("", " "):
                        continue
                    longer = text + letter
                    if longer not in states:
                        states[longer] = self.grow(text, states[text], letter)
                    old = new.get(longer, (-inf, -inf))
                    # The same letter twice needs a blank in between.
                    new[longer] = old[0], add(old[1], (b if letter == last else both) + p)
            if len(new) > self.width:
                ranked = sorted(new, key=lambda t: add(*new[t]) + states[t][0], reverse=True)
                new = {t: new[t] for t in ranked[: self.width]}
            beam = new
        # The clips stop at a random place, so the end gets no points for being a good end of a word or sentence.
        results = {}
        for text, (b, l) in beam.items():
            sentence, sound = text.rstrip(), add(b, l)
            state = states[text] if text == sentence else states[sentence]
            if sentence in results:
                sound = add(sound, results[sentence][0])
            results[sentence] = sound, sound + state[0]
        return sorted(((t, s, total) for t, (s, total) in results.items()), key=lambda r: -r[2])
