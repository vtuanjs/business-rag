"""Tests for the foreign_language domain tools: regular-verb conjugation,
noun pluralization, definite articles, and number-to-words spelling."""

from tools.foreign_language.tools import (
    conjugate_verb,
    definite_article,
    number_to_words,
    pluralize_noun,
)


class TestConjugateVerb:
    def test_spanish_ar_verb(self):
        assert (
            conjugate_verb.invoke({"infinitive": "hablar", "language": "es", "person": "1s"})
            == "hablo"
        )
        assert (
            conjugate_verb.invoke({"infinitive": "hablar", "language": "es", "person": "3p"})
            == "hablan"
        )

    def test_french_er_verb(self):
        assert (
            conjugate_verb.invoke({"infinitive": "parler", "language": "fr", "person": "1s"})
            == "parle"
        )

    def test_english_third_person_singular(self):
        assert (
            conjugate_verb.invoke({"infinitive": "walk", "language": "en", "person": "3s"})
            == "walks"
        )

    def test_english_third_person_singular_adds_es_after_sibilant(self):
        assert (
            conjugate_verb.invoke({"infinitive": "watch", "language": "en", "person": "3s"})
            == "watches"
        )

    def test_irregular_verb_rejected(self):
        assert conjugate_verb.invoke(
            {"infinitive": "ser", "language": "es", "person": "1s"}
        ).startswith("Error:")

    def test_unsupported_language_rejected(self):
        assert conjugate_verb.invoke(
            {"infinitive": "sein", "language": "de", "person": "1s"}
        ).startswith("Error:")

    def test_verb_not_matching_any_ending_rejected(self):
        assert conjugate_verb.invoke(
            {"infinitive": "xyz", "language": "es", "person": "1s"}
        ).startswith("Error:")


class TestPluralizeNoun:
    def test_spanish_vowel_ending(self):
        assert pluralize_noun.invoke({"noun": "gato", "language": "es"}) == "gatos"

    def test_english_sibilant_ending(self):
        assert pluralize_noun.invoke({"noun": "box", "language": "en"}) == "boxes"

    def test_english_consonant_y(self):
        assert pluralize_noun.invoke({"noun": "city", "language": "en"}) == "cities"

    def test_french_already_plural_form(self):
        assert pluralize_noun.invoke({"noun": "prix", "language": "fr"}) == "prix"

    def test_empty_rejected(self):
        assert pluralize_noun.invoke({"noun": "", "language": "en"}).startswith("Error:")


class TestDefiniteArticle:
    def test_spanish_masculine(self):
        assert (
            definite_article.invoke({"noun": "gato", "language": "es", "gender": "masculine"})
            == "el gato"
        )

    def test_french_elides_before_vowel(self):
        assert (
            definite_article.invoke({"noun": "amie", "language": "fr", "gender": "feminine"})
            == "l'amie"
        )

    def test_german_neuter(self):
        assert (
            definite_article.invoke({"noun": "Haus", "language": "de", "gender": "neuter"})
            == "das Haus"
        )

    def test_spanish_has_no_neuter(self):
        assert definite_article.invoke(
            {"noun": "gato", "language": "es", "gender": "neuter"}
        ).startswith("Error:")

    def test_plural(self):
        assert (
            definite_article.invoke(
                {"noun": "gatos", "language": "es", "gender": "masculine", "plural": True}
            )
            == "los gatos"
        )


class TestNumberToWords:
    def test_french_seventy_one_idiom(self):
        assert number_to_words.invoke({"number": 71, "language": "fr"}) == "soixante et onze"

    def test_german_compound(self):
        assert number_to_words.invoke({"number": 21, "language": "de"}) == "einundzwanzig"

    def test_spanish_hundreds(self):
        assert (
            number_to_words.invoke({"number": 345, "language": "es"})
            == "trescientos cuarenta y cinco"
        )

    def test_english_thousands(self):
        assert number_to_words.invoke({"number": 1234, "language": "en"}) == (
            "one thousand two hundred thirty-four"
        )

    def test_negative_rejected(self):
        assert number_to_words.invoke({"number": -1, "language": "en"}).startswith("Error:")

    def test_too_large_rejected(self):
        assert number_to_words.invoke({"number": 100000, "language": "en"}).startswith("Error:")

    def test_unsupported_language_rejected(self):
        assert number_to_words.invoke({"number": 5, "language": "it"}).startswith("Error:")
