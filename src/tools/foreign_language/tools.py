"""Raw foreign_language domain tools: deterministic morphology and
number-naming rules for English/Spanish/French/German — deliberately scoped
tighter than `docs/tutor-domain-catalog.json`'s original wishlist
(translate/vocabulary_lookup/sentence_correct are dropped; see that file's
notes for why). Everything here is a closed-form grammatical *rule*, not a
dictionary/translation lookup: this project's "no live data, no embedded
reference dataset" stance (see `docs/tutor-domain-catalog.json`'s
`geography`/`history` entries, and chemistry's own dropped `periodic_lookup`)
rules out arbitrary word/sentence translation as a deterministic tool the
same way it rules out country-fact or periodic-table lookups — that
knowledge belongs to the model itself (`escalation_tools_agent` when no
domain fits), not a hand-authored table here. `conjugate_verb` only handles
*regular* verbs (a closed rule set, like `tools.measurement`'s unit
conversion factors) and explicitly rejects a short list of common
irregulars rather than guessing. Wrapped as a single sub-agent for callers in
`tools.foreign_language.agent`.
"""

from langchain_core.tools import tool

_SUPPORTED_CONJUGATION_LANGUAGES = {"en", "es", "fr"}
_PERSONS = ("1s", "2s", "3s", "1p", "2p", "3p")

# A handful of very common irregular verbs per language, rejected explicitly
# rather than silently mis-conjugated by the regular-verb rules below.
_IRREGULAR_VERBS = {
    "en": {"be", "have", "go", "do", "say"},
    "es": {"ser", "estar", "ir", "tener", "hacer", "decir"},
    "fr": {"être", "avoir", "aller", "faire", "dire"},
}

_ES_PRESENT_ENDINGS = {
    "ar": ("o", "as", "a", "amos", "áis", "an"),
    "er": ("o", "es", "e", "emos", "éis", "en"),
    "ir": ("o", "es", "e", "imos", "ís", "en"),
}

_FR_PRESENT_ENDINGS = {
    "er": ("e", "es", "e", "ons", "ez", "ent"),
    "ir": ("is", "is", "it", "issons", "issez", "issent"),
    "re": ("s", "s", "", "ons", "ez", "ent"),
}


@tool
def conjugate_verb(infinitive: str, language: str, person: str) -> str:
    """Conjugate a *regular* verb in the present tense for one grammatical
    person. `language` is "en", "es", or "fr". `person` is one of "1s"
    (I/yo/je), "2s" (you/tú/tu), "3s" (he-she-it/él-ella/il-elle), "1p"
    (we/nosotros/nous), "2p" (you-all/vosotros/vous), "3p"
    (they/ellos/ils). Only handles verbs that follow the regular pattern for
    their ending (-ar/-er/-ir for Spanish, -er/-ir/-re for French, regular
    -s for English) — rejects a short list of common irregular verbs rather
    than guessing. Use this instead of conjugating by hand. Example:
    conjugate_verb("hablar", "es", "1s") -> "hablo".
    """
    if language not in _SUPPORTED_CONJUGATION_LANGUAGES:
        return (
            f"Error: language must be one of {', '.join(sorted(_SUPPORTED_CONJUGATION_LANGUAGES))}."
        )
    if person not in _PERSONS:
        return f"Error: person must be one of {', '.join(_PERSONS)}."
    verb = infinitive.strip().lower()
    if not verb:
        return "Error: infinitive must not be empty."
    if verb in _IRREGULAR_VERBS[language]:
        return f"Error: {infinitive!r} is irregular; this tool only conjugates regular verbs."
    index = _PERSONS.index(person)
    if language == "en":
        return (
            verb
            if index != 2
            else (verb + "es" if verb.endswith(("s", "x", "z", "ch", "sh")) else verb + "s")
        )
    if language == "es":
        for suffix, endings in _ES_PRESENT_ENDINGS.items():
            if verb.endswith(suffix):
                return verb[: -len(suffix)] + endings[index]
        return "Error: infinitive must end in -ar, -er, or -ir."
    for suffix, endings in _FR_PRESENT_ENDINGS.items():
        if verb.endswith(suffix):
            return verb[: -len(suffix)] + endings[index]
    return "Error: infinitive must end in -er, -ir, or -re."


_SUPPORTED_PLURAL_LANGUAGES = {"en", "es", "fr"}


@tool
def pluralize_noun(noun: str, language: str) -> str:
    """Pluralize a noun using regular pluralization rules. `language` is
    "en", "es", or "fr". Rule-based only (no dictionary), so irregular
    plurals (e.g. English "mouse"/"mice") won't be caught. Use this instead
    of guessing the plural form. Example: pluralize_noun("gato", "es") ->
    "gatos".
    """
    if language not in _SUPPORTED_PLURAL_LANGUAGES:
        return f"Error: language must be one of {', '.join(sorted(_SUPPORTED_PLURAL_LANGUAGES))}."
    word = noun.strip()
    if not word:
        return "Error: noun must not be empty."
    lower = word.lower()
    if language == "en":
        if lower.endswith(("s", "x", "z", "ch", "sh")):
            return word + "es"
        if lower.endswith("y") and lower[-2:-1] not in "aeiou":
            return word[:-1] + "ies"
        return word + "s"
    if language == "es":
        if lower.endswith(("a", "e", "i", "o", "u")):
            return word + "s"
        if lower.endswith("z"):
            return word[:-1] + "ces"
        return word + "es"
    if lower.endswith(("s", "x", "z")):
        return word
    return word + "s"


_ARTICLE_LANGUAGES = {"es", "fr", "de"}
_GENDERS = {"masculine", "feminine", "neuter"}

_DEFINITE_ARTICLES = {
    "es": {
        (False, "masculine"): "el",
        (False, "feminine"): "la",
        (True, "masculine"): "los",
        (True, "feminine"): "las",
    },
    "fr": {
        (False, "masculine"): "le",
        (False, "feminine"): "la",
        (True, "masculine"): "les",
        (True, "feminine"): "les",
    },
    "de": {
        (False, "masculine"): "der",
        (False, "feminine"): "die",
        (False, "neuter"): "das",
        (True, "masculine"): "die",
        (True, "feminine"): "die",
        (True, "neuter"): "die",
    },
}

_FR_VOWELS = "aeiouyàâäéèêëîïôöùûü"


@tool
def definite_article(noun: str, language: str, gender: str, plural: bool = False) -> str:
    """Return the correct definite article for a noun given its grammatical
    gender. `language` is "es" (no neuter), "fr" (no neuter; elides to "l'"
    before a vowel), or "de" (masculine/feminine/neuter). Use this instead
    of recalling the article rules yourself. Example: definite_article(
    "gato", "es", "masculine") -> "el gato".
    """
    if language not in _ARTICLE_LANGUAGES:
        return f"Error: language must be one of {', '.join(sorted(_ARTICLE_LANGUAGES))}."
    if gender not in _GENDERS:
        return f"Error: gender must be one of {', '.join(sorted(_GENDERS))}."
    word = noun.strip()
    if not word:
        return "Error: noun must not be empty."
    if gender == "neuter" and language != "de":
        return f"Error: {language!r} has no neuter gender."
    article = _DEFINITE_ARTICLES[language][(plural, gender)]
    if language == "fr" and not plural and word[:1].lower() in _FR_VOWELS:
        return f"l'{word}"
    return f"{article} {word}"


_ONES_EN = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS_EN = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_ONES_ES = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
]
_VEINTI_ES = [
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
]
_TENS_ES = {
    30: "treinta",
    40: "cuarenta",
    50: "cincuenta",
    60: "sesenta",
    70: "setenta",
    80: "ochenta",
    90: "noventa",
}
_HUNDREDS_ES = {
    1: "ciento",
    2: "doscientos",
    3: "trescientos",
    4: "cuatrocientos",
    5: "quinientos",
    6: "seiscientos",
    7: "setecientos",
    8: "ochocientos",
    9: "novecientos",
}

_ONES_FR = [
    "zéro",
    "un",
    "deux",
    "trois",
    "quatre",
    "cinq",
    "six",
    "sept",
    "huit",
    "neuf",
    "dix",
    "onze",
    "douze",
    "treize",
    "quatorze",
    "quinze",
    "seize",
    "dix-sept",
    "dix-huit",
    "dix-neuf",
]
_TENS_FR = {
    20: "vingt",
    30: "trente",
    40: "quarante",
    50: "cinquante",
    60: "soixante",
    80: "quatre-vingt",
}

_ONES_DE = [
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
]
_TENS_DE = {
    20: "zwanzig",
    30: "dreißig",
    40: "vierzig",
    50: "fünfzig",
    60: "sechzig",
    70: "siebzig",
    80: "achtzig",
    90: "neunzig",
}

_MAX_NUMBER_TO_WORDS = 9999


def _en_words(n: int) -> str:
    if n < 20:
        return _ONES_EN[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS_EN[t] + (f"-{_ONES_EN[o]}" if o else "")
    if n < 1000:
        h, r = divmod(n, 100)
        s = f"{_ONES_EN[h]} hundred"
        return s + (f" {_en_words(r)}" if r else "")
    th, r = divmod(n, 1000)
    return f"{_en_words(th)} thousand" + (f" {_en_words(r)}" if r else "")


def _es_two_digit(n: int) -> str:
    if n <= 20:
        return _ONES_ES[n]
    if n <= 29:
        return _VEINTI_ES[n - 21]
    t, r = divmod(n, 10)
    base = _TENS_ES[t * 10]
    return base + (f" y {_ONES_ES[r]}" if r else "")


def _es_words(n: int) -> str:
    if n < 100:
        return _es_two_digit(n)
    if n == 100:
        return "cien"
    if n < 1000:
        h, r = divmod(n, 100)
        s = _HUNDREDS_ES[h]
        return s + (f" {_es_words(r)}" if r else "")
    th, r = divmod(n, 1000)
    s = "mil" if th == 1 else f"{_es_words(th)} mil"
    return s + (f" {_es_words(r)}" if r else "")


def _fr_two_digit(n: int) -> str:
    if n < 20:
        return _ONES_FR[n]
    if n < 70:
        base = (n // 10) * 10
        r = n - base
        word = _TENS_FR[base]
        if r == 0:
            return word
        if r == 1:
            return f"{word} et un"
        return f"{word}-{_ONES_FR[r]}"
    if n < 80:
        r = n - 60
        return "soixante et onze" if r == 11 else f"soixante-{_ONES_FR[r]}"
    if n == 80:
        return "quatre-vingts"
    return f"quatre-vingt-{_ONES_FR[n - 80]}"


def _fr_words(n: int) -> str:
    if n < 100:
        return _fr_two_digit(n)
    if n < 1000:
        h, r = divmod(n, 100)
        base = "cent" if h == 1 else f"{_ONES_FR[h]} cent" + ("s" if r == 0 else "")
        return base + (f" {_fr_two_digit(r)}" if r else "")
    th, r = divmod(n, 1000)
    base = "mille" if th == 1 else f"{_fr_words(th)} mille"
    return base + (f" {_fr_words(r)}" if r else "")


def _de_two_digit(n: int) -> str:
    if n < 20:
        return _ONES_DE[n]
    t, r = divmod(n, 10)
    if r == 0:
        return _TENS_DE[t * 10]
    one = "ein" if r == 1 else _ONES_DE[r]
    return f"{one}und{_TENS_DE[t * 10]}"


def _de_hundreds(n: int) -> str:
    if n < 100:
        return _de_two_digit(n)
    h, r = divmod(n, 100)
    one = "ein" if h == 1 else _ONES_DE[h]
    base = f"{one}hundert"
    return base + (_de_two_digit(r) if r else "")


def _de_words(n: int) -> str:
    if n < 1000:
        return _de_hundreds(n)
    th, r = divmod(n, 1000)
    one = "ein" if th == 1 else _ONES_DE[th]
    base = f"{one}tausend"
    return base + (_de_hundreds(r) if r else "")


_NUMBER_TO_WORDS_LANGUAGES = {"en": _en_words, "es": _es_words, "fr": _fr_words, "de": _de_words}


@tool
def number_to_words(number: int, language: str) -> str:
    """Spell out a non-negative integer (0-9999) as words in "en", "es",
    "fr", or "de", following each language's standard number-naming rules
    (including irregularities like French's base-20 70s/80s/90s or German's
    compound forms). Use this instead of spelling it out yourself. Example:
    number_to_words(71, "fr") -> "soixante et onze".
    """
    if language not in _NUMBER_TO_WORDS_LANGUAGES:
        return f"Error: language must be one of {', '.join(sorted(_NUMBER_TO_WORDS_LANGUAGES))}."
    if number < 0 or number > _MAX_NUMBER_TO_WORDS:
        return f"Error: number must be between 0 and {_MAX_NUMBER_TO_WORDS}."
    return _NUMBER_TO_WORDS_LANGUAGES[language](number)


RAW_TOOLS = [
    conjugate_verb,
    pluralize_noun,
    definite_article,
    number_to_words,
]
