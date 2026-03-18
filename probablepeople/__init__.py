#!/usr/bin/python

import os
import re
import string
import typing
import warnings

import probableparsing
import pycrfsuite
from doublemetaphone import doublemetaphone

from .gender import gender_names
from .ratios import ratios

Feature = dict[str, typing.Union[str, bool, "Feature"]]

LABELS = [
    "PrefixMarital",
    "PrefixOther",
    "GivenName",
    "FirstInitial",
    "MiddleName",
    "MiddleInitial",
    "Surname",
    "LastInitial",
    "SuffixGenerational",
    "SuffixOther",
    "Nickname",
    "And",
    "CorporationName",
    "CorporationNameOrganization",
    "CorporationNameAndCompany",
    "CorporationNameBranchType",
    "CorporationNameBranchIdentifier",
    "CorporationCommitteeType",
    "CorporationLegalType",
    "ShortForm",
    "ProxyFor",
    "AKA",
]

PARENT_LABEL = "Name"
GROUP_LABEL = "NameCollection"

MODEL_FILES = {
    "generic": "generic_learned_settings.crfsuite",
    "person": "person_learned_settings.crfsuite",
    "company": "company_learned_settings.crfsuite",
}
# default model file to use if user doesn't specify a model file
MODEL_FILE = MODEL_FILES["generic"]

VOWELS_Y = tuple("aeiouy")
PREPOSITIONS = {"for", "to", "of", "on"}


def _loadTagger(model_type: str) -> pycrfsuite.Tagger:
    tagger = pycrfsuite.Tagger()
    try:
        tagger.open(
            os.path.split(os.path.abspath(__file__))[0] + "/" + MODEL_FILES[model_type]
        )
    except OSError:
        tagger = None
        warnings.warn(
            "You must train the model (parserator train [traindata] [modulename]) to create the %s file before you can use the parse and tag methods"
            % MODEL_FILES[model_type]
        )

    return tagger


TAGGERS = {model_type: _loadTagger(model_type) for model_type in MODEL_FILES}

TAGGER = _loadTagger("generic")


def parse(raw_string: str, type: typing.Optional[str] = None) -> list[tuple[str, str]]:
    if type is None:
        type = "generic"
    tagger = TAGGERS[type]
    if not tagger:
        raise OSError(
            f"""
MISSING MODEL FILE: {MODEL_FILES[type]}
You must train the model before you can use the parse and tag methods
To train the model annd create the model file, run:
parserator train [traindata] [modulename]"""
        )

    tokens = tokenize(raw_string)
    if not tokens:
        return []

    features = tokens2features(tokens)

    tags = tagger.tag(features)
    return list(zip(tokens, tags))


def tag(
    raw_string: str, type: typing.Optional[str] = None
) -> tuple[dict[str, str], str]:
    tagged = {}

    prev_label = None
    and_label = False
    proxy_label = False
    aka_label = False

    interrupting_tags = (
        "CorporationNameOrganization",
        "CorporationNameBranchType",
        "CorporationNameBranchIdentifier",
        "ProxiedCorporationNameOrganization",
        "OtherCorporationNameOrganization",
        "OtherCorporationNameBranchType",
        "OtherCorporationNameBranchIdentifier",
    )

    for token, label in parse(raw_string, type):

        if label == "And":
            and_label = True
        elif label == "AKA":
            aka_label = True
        elif label == "ProxyFor":
            proxy_label = True

        elif and_label and label in tagged:
            label = "Second" + label
        elif aka_label and label in tagged:
            label = "Other" + label
        elif proxy_label and label in tagged:
            label = "Proxied" + label

        if label not in tagged:
            tagged[label] = [token]

        elif label == prev_label or prev_label in interrupting_tags:
            tagged[label].append(token)
        elif label in interrupting_tags:
            tagged[label].append(token)

        else:
            raise RepeatedLabelError(raw_string, parse(raw_string), label)

        prev_label = label

    tagged_name = {}
    for label in tagged:
        component = " ".join(tagged[label])
        component = component.strip(" ,;")
        tagged_name[label] = component

    if "CorporationName" in tagged_name or "ShortForm" in tagged_name:
        name_type = "Corporation"
    elif and_label:
        name_type = "Household"
    else:
        name_type = "Person"

    return tagged_name, name_type


def tokenize(raw_string: str) -> list[str]:

    if isinstance(raw_string, bytes):
        raw_string = raw_string.decode()

    re_tokens = re.compile(
        r"""
    \bc/o\b
    |
    [("']*\b[^\s\/,;#&()]+\b[.,;:'")]* # ['a-b. cd,ef- '] -> ['a-b.', 'cd,', 'ef']
    |
    [#&@/]
    """,
        re.I | re.VERBOSE | re.UNICODE,
    )

    tokens = re_tokens.findall(raw_string)

    if not tokens:
        return []

    return tokens


def tokens2features(tokens) -> list[Feature]:

    feature_sequence = [tokenFeatures(tokens[0])]
    previous_features = feature_sequence[-1].copy()

    seen_comma = False

    for token in tokens[1:]:
        token_features = tokenFeatures(token)
        if not seen_comma and previous_features["comma"]:
            seen_comma = True
        if seen_comma:
            token_features["seen.comma"] = True

        current_features = token_features.copy()

        feature_sequence[-1]["next"] = current_features
        token_features["previous"] = previous_features

        feature_sequence.append(token_features)

        previous_features = current_features

    if len(feature_sequence) > 1:
        feature_sequence[0]["rawstring.start"] = True
        feature_sequence[-1]["rawstring.end"] = True
        feature_sequence[1]["previous"]["rawstring.start"] = True  # type: ignore [index]
        feature_sequence[-2]["next"]["rawstring.end"] = True  # type: ignore [index]

    else:
        feature_sequence[0]["singleton"] = True

    return feature_sequence


def tokenFeatures(token: str) -> Feature:
    """Extract features from a token for named entity recognition."""
    features: Feature = {
        "token": token,
        "lower": token.lower(),
        "upper": token.upper(),
        "title": token.title(),
        "all_caps": token.isupper(),
        "all_lower": token.islower(),
        "title_case": token.istitle(),
        "length": len(token),
        "digits": digits(token),
        "has_hyphen": "-" in token,
        "has_period": "." in token,
        "first_char": token[0] if token else "",
        "last_char": token[-1] if token else "",
    }
    
    # Vowel ratio
    features["vowel_ratio"] = vowelRatio(token)
    
    # Check if token is in various dictionaries
    lower_token = token.lower()
    features["in_gender_names"] = lower_token in gender_names
    features["in_ratios"] = lower_token in ratios
    
    # Check if token is a preposition
    features["is_preposition"] = lower_token in PREPOSITIONS
    
    # Common prefixes (marital and other)
    common_prefixes = {"mr", "mrs", "ms", "miss", "dr", "prof", "rev", "hon", "sir", "madam"}
    features["is_prefix"] = lower_token in common_prefixes
    
    # Common suffixes (generational and other)
    common_suffixes = {"jr", "sr", "ii", "iii", "iv", "v", "esq", "phd", "md", "dds"}
    features["is_suffix"] = lower_token in common_suffixes
    
    # Common name particles
    features["is_and"] = lower_token == "and" or lower_token == "&"
    
    # Double metaphone encoding
    try:
        metaphone = doublemetaphone(token)
        features["doublemetaphone"] = metaphone[0] if metaphone[0] else ""
    except:
        features["doublemetaphone"] = ""
    
    # Ngram features (bigrams and trigrams)
    features["bigrams"] = list(ngrams(token, 2))
    features["trigrams"] = list(ngrams(token, 3))
    
    # First and last characters
    if len(token) > 1:
        features["first_two"] = token[:2]
        features["last_two"] = token[-2:]
    else:
        features["first_two"] = ""
        features["last_two"] = ""
    
    if len(token) > 2:
        features["first_three"] = token[:3]
        features["last_three"] = token[-3:]
    else:
        features["first_three"] = ""
        features["last_three"] = ""
    
    # Check for common corporation indicators
    corp_suffixes = {"inc", "llc", "ltd", "corp", "corporation", "co", "company", "llp", "lp"}
    features["is_corp_suffix"] = lower_token in corp_suffixes
    
    # Check for numeric token
    features["is_numeric"] = token.isdigit()
    
    # Check for punctuation-only token
    features["is_punct"] = all(c in string.punctuation for c in token) if token else False
    
    # Comma feature (initialized to False, will be set during feature sequence processing)
    features["comma"] = token == ","
    
    return features


def vowelRatio(token: str) -> typing.Union[int, bool]:
    n_chars = len(token)
    if n_chars > 1:
        n_vowels = sum(token.count(c) for c in VOWELS_Y)
        return int(n_vowels // float(n_chars))
    else:
        return False


def digits(token: str) -> typing.Literal["all_digits", "some_digits", "no_digits"]:
    if token.isdigit():
        return "all_digits"
    elif set(token) & set(string.digits):
        return "some_digits"
    else:
        return "no_digits"


def ngrams(word: str, n: int = 2) -> typing.Generator[str, None, None]:
    return ("".join(letters) for letters in zip(*[word[i:] for i in range(n)]))


class RepeatedLabelError(probableparsing.RepeatedLabelError):
    REPO_URL = "https://github.com/datamade/probablepeople/issues/new"
    DOCS_URL = "https://probablepeople.readthedocs.io/"
