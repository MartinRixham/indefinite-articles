"""Tell text in other languages from English, by its script and its most common words."""

import re
import unicodedata

SCRIPT_CHARACTERS = 500  # of the text, looked at to find its script
MIN_WORDS = 3            # different common words needed to call a text in the Latin script foreign
MIN_ENGLISH_WORDS = 2    # different common words needed to call a text English

# Words that other languages also use (German "was" and "will", Hungarian "is", Finnish "on") are left out.
ENGLISH_WORDS = frozenset(
    "the of and to that with are by from it this have not you his they how why what who your its can their "
    "we our after into about been were which would could more than when where but says new".split())

# Very common words of languages in the Latin script. Words that are also common in English
# text (German "die" and "was", Dutch "in", or "s", as in "it's") are left out.
FOREIGN_WORDS = frozenset((
    # German
    "der das und ist nicht ein eine einen einer eines dem den des mit für auf von im zu sich auch wie bei nach "
    "aus wird werden sind über zum zur durch oder wir ich sie es vom um "
    # French
    "le la les de du et est une un des dans pour que qui sur pas au aux avec par ce cette ses sont plus il elle "
    "nous vous ne en qu été leur comme mais "
    # Spanish
    "el los las del y por con una para como más su sus lo al se fue este esta entre desde sobre son ha "
    # Portuguese
    "o os da dos das em um uma não na nos nas ao pelo pela mais foi são com é e "
    # Italian
    "di che il lo gli della delle dei nel nella per sono più alla dal anche ma ed è si "
    # Dutch
    "het een van voor niet zijn op te dat met aan ook maar bij naar wordt uit deze worden hij "
    # Swedish, Danish, Norwegian
    "och att det som är på av för inte till har ett om från kan og er til ikke af på fra ved jeg vi med "
    # Finnish, Estonian, Hungarian
    "ja ei oli että se ovat mutta myös kun ole sekä hän joka voi jo vain kuin nyt vuoden mukaan jälkeen "
    "kanssa sen sitä tämä nämä miten olla eivät ta kui az egy és hogy nem meg van volt ez "
    # Polish, Czech, Slovak, Croatian, Slovenian
    "w z na nie się jest że od po przez jak dla są oraz ale je že ve v které jako který byl za sa ako "
    "su koji koje što iz ne kako ki ter "
    # Romanian, Turkish
    "și în din cu este care pe mai sau nu fost ve bir bu için ile olarak daha çok olan gibi "
    # Indonesian, Malay, Vietnamese
    "yang dan dengan untuk ini itu dari tidak ke akan pada dalam adalah của và là có được trong những các "
    "một không người cho với đã"
).split()) - ENGLISH_WORDS


def _is_latin(text: str) -> bool:
    """Whether most letters of `text` are in the Latin script (also true if there are none)."""
    letters = [character for character in text[:SCRIPT_CHARACTERS] if character.isalpha()]
    latin = sum(character.isascii() or unicodedata.name(character, "").startswith("LATIN") for character in letters)
    return 2 * latin >= len(letters)


def is_foreign(text: str) -> bool | None:
    """Whether `text` is in a language other than English; None if it is too short to tell."""
    if not _is_latin(text):
        return True
    # Distinct words, so that a name repeated in an English text ("Al", "La") counts only once.
    words = set(re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", text).lower()))
    english, foreign = len(words & ENGLISH_WORDS), len(words & FOREIGN_WORDS)
    if foreign >= MIN_WORDS and foreign > english:
        return True
    if english >= MIN_ENGLISH_WORDS and english >= foreign:
        return False
    return None
