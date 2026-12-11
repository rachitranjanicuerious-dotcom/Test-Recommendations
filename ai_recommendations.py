import re
import streamlit as st
from matplotlib.ticker import MultipleLocator
from matplotlib.ticker import MaxNLocator
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from state import RelevanceState
from io import BytesIO
from collections import defaultdict
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)
import plotly.express as px
import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from docx import Document
from docx.shared import (
    Inches,
    Pt,
    RGBColor
)

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import (
    WD_TABLE_ALIGNMENT,
    WD_CELL_VERTICAL_ALIGNMENT
)

from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import textwrap
import difflib
from llm import llm

class FeatureRecommendation(BaseModel):
    product_feature: str
    priority: Literal["Highest", "High", "Moderate", "Lower"]
    analysis: str
    supporting_publication_numbers: list[str]
    technical_importance_score: int = Field(default=0, ge=0, le=5)
    evidence_strength_score: int = Field(default=0, ge=0, le=5)

class DesignAlternative(BaseModel):
    existing_approach: str
    patent_limitations: str
    alternative_approach: str
    technical_rationale: str
    supporting_publication_numbers: list[str]

class PortfolioInsight(BaseModel):
    title: str
    observation: str
    technical_significance: str
    supporting_publication_numbers: list[str]

class StrategicAction(BaseModel):
    action: str
    priority: Literal["High", "Medium", "Low"]
    timeline: Literal["Immediate", "Short-term", "Medium-term"]
    rationale: str
    associated_features: list[str]
    supporting_publication_numbers: list[str]
    expected_outcome: str
    suggested_team: str

class JurisdictionInsight(BaseModel):
    jurisdiction: str
    country_code: str
    high_concern_patents: int
    lower_concern_patents: int
    total_patents: int
    high_concern_publication_numbers: list[str]
    lower_concern_publication_numbers: list[str]
    analysis: str
    recommended_action: str    

class AIRecommendationsOutput(BaseModel):
    executive_summary: str
    critical_features: list[FeatureRecommendation]
    design_alternatives: list[DesignAlternative]
    portfolio_insights: list[PortfolioInsight]
    strategic_actions: list[StrategicAction]
    final_assessment: str
    unresolved_uncertainties: list[str]
    jurisdiction_insights: list[JurisdictionInsight]


ai_recommendations_parser = PydanticOutputParser(
    pydantic_object=AIRecommendationsOutput
)

# ----------------- schemas for feature consolidation ------------------

class CanonicalFeatures(BaseModel):
    features: list[str]


class FeatureMapping(BaseModel):
    mapping: dict[str, str]


canonical_features_parser = PydanticOutputParser(
    pydantic_object=CanonicalFeatures
)

feature_mapping_parser = PydanticOutputParser(
    pydantic_object=FeatureMapping
)

OTHER_FEATURE_LABEL = "Other"

# ============================================================
# 6.2 HELPER FUNCTIONS
# ============================================================


def _get_value(record, key, default=None):
    """
    Safely retrieve values from dictionaries, pandas-like rows and objects.

    Field names are matched case-insensitively and tolerate differences
    such as "Family Members", "FAMILY MEMBERS" and "family_members".
    """
    if record is None:
        return default

    if isinstance(record, dict):
        if key in record:
            return record.get(key, default)
        items = record.items()
    elif callable(getattr(record, "get", None)):
        try:
            exact_value = record.get(key, default)
            if exact_value is not default:
                return exact_value
            items = record.items()
        except Exception:
            items = []
    else:
        exact_value = getattr(record, key, default)
        if exact_value is not default:
            return exact_value
        items = getattr(record, "__dict__", {}).items()

    def normalize_field_name(value):
        return re.sub(r"[^a-z0-9]", "", str(value).lower())

    target = normalize_field_name(key)
    for existing_key, value in items:
        if normalize_field_name(existing_key) == target:
            return value

    for attribute_name in dir(record):
        if normalize_field_name(attribute_name) == target:
            try:
                return getattr(record, attribute_name)
            except Exception:
                pass

    return default


# ============================================================
# 6.1 PRODUCT FEATURE CANONICALIZATION
# ============================================================

def canonicalize_product_feature(feature):
    """
    Technology-independent string normalization.
    Used for exact/near-exact text matching, not semantic matching.
    """

    text = str(feature or "").strip().lower()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Keep compatibility if other parts of the application use this helper.
def _normalize_feature(feature):
    return canonicalize_product_feature(feature)


# ============================================================
# 6.2 EXTRACT ALL DISTINCT CANONICAL PRODUCT FEATURES
# ============================================================

def build_canonical_features(product_description):
    """
    Extract all distinct technical features from the product
    description.

    There is no maximum feature limit.

    Semantically equivalent descriptions should be consolidated
    by the LLM.
    """

    if not product_description or not product_description.strip():
        return []

    prompt = f"""
Break the product description below into ALL of its distinct
core technical features.

PRODUCT DESCRIPTION:
{product_description}

RULES:

Extract every meaningful technical feature explicitly supported by the product description. Each feature must be a concise label of no more than 15 words.

Each feature must identify a specific technical function, mechanism, component, architecture, or implementation that can support meaningful patent-to-product comparison.

Identify the underlying technical concept before creating a feature label. Different descriptions of the same concept must be represented by one canonical feature.

Do not create separate features for different levels of description of the same technology. In particular, do not separately extract:

- A technology and its general method of operation.
- A system and the general function it performs.
- A technical function and its intended purpose or benefit.
- A technology and its broad application or production context.
- A general process and alternative wording describing that same process.

Preserve technically distinct mechanisms, components, architectures, and implementations, even when they serve the same overall function. Do not merge distinct technical aspects merely because they belong to the same technology area.

A method, pathway, process, system, or implementation may be extracted separately only when the product description provides enough information to establish that it represents a technically distinct aspect.

Do not extract broad application areas, intended benefits, general objectives, or umbrella technology descriptions as independent features when their technical content is already represented by more specific features.

Use only information explicitly stated or directly supported by the product description. Do not invent features or infer unsupported technical details.

Before finalizing, compare every pair of extracted features. Ask whether they represent different technical capabilities or merely different descriptions, purposes, or levels of abstraction of the same capability. Merge the latter.

Return the complete list of distinct canonical technical features. Prioritize meaningful technical distinctions over the number of extracted features. Do not create additional features merely to make the list more comprehensive.

{canonical_features_parser.get_format_instructions()}
"""

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    parsed = canonical_features_parser.parse(
        response.content
    )

    features = []
    seen = set()

    for feature in parsed.features:

        cleaned = re.sub(
            r"\s+",
            " ",
            str(feature or "")
        ).strip()

        normalized = canonicalize_product_feature(cleaned)

        if cleaned and normalized and normalized not in seen:

            features.append(cleaned)
            seen.add(normalized)

    return features


# ============================================================
# 6.4 MAP PATENT FEATURES TO CANONICAL PRODUCT FEATURES
# ============================================================

def map_features_to_canonical(raw_features, canonical_features):
    """
    Map raw patent comparison feature descriptions to the
    canonical product features.

    A raw feature is mapped only when there is a genuine
    technical relationship.

    Unrelated or unmappable features receive None and are
    excluded from the feature concentration analysis.
    """

    raw_features = sorted(set(raw_features))

    if not raw_features or not canonical_features:
        return {}

    prompt = f"""
Map each RAW FEATURE to the most appropriate CANONICAL FEATURE.

CANONICAL FEATURES:
{json.dumps(canonical_features, indent=2)}

RAW FEATURES:
{json.dumps(raw_features, indent=2)}

RULES:

1. Map a raw feature only when it has a genuine technical
   relationship with a canonical feature.

2. Consider technical meaning, not just similarity in wording.

3. A raw feature may be expressed using synonyms, abbreviations,
   or different technical terminology.

4. Do not force unrelated features into a canonical category.

5. Do not map a feature merely because one canonical feature
   is the closest available option.

6. If no canonical feature is a reasonable technical match,
   return exactly "UNMAPPED".

7. Do not invent new canonical feature labels.

8. Every raw feature must appear as a key, exactly as written.

9. Every mapped value must be copied exactly from the
   canonical feature list, or be "UNMAPPED".

{feature_mapping_parser.get_format_instructions()}
"""

    response = llm.invoke([
        HumanMessage(content=prompt)
    ])

    raw_mapping = feature_mapping_parser.parse(
        response.content
    ).mapping

    # Normalize mapping keys to tolerate case and whitespace.
    key_lookup = {
        canonicalize_product_feature(key): value
        for key, value in raw_mapping.items()
    }

    # Canonical label lookup.
    value_lookup = {
        canonicalize_product_feature(label): label
        for label in canonical_features
    }

    result = {}

    for raw in raw_features:

        candidate = raw_mapping.get(raw)

        if candidate is None:

            candidate = key_lookup.get(
                canonicalize_product_feature(raw)
            )

        label = None

        if candidate:

            candidate_text = str(candidate).strip()

            if candidate_text.upper() != "UNMAPPED":

                # First try exact normalized canonical label.
                label = value_lookup.get(
                    canonicalize_product_feature(candidate_text)
                )

        # Do not automatically map the original raw feature
        # to its closest canonical feature.
        result[raw] = label

    return result


# ============================================================
# 6.5 COLLECT RAW FEATURES FROM PATENT RESULTS
# ============================================================

def _collect_raw_features(patent_results):
    """
    Collect distinct patent comparison features that have
    an actual non-No-Match comparison classification.

    Blank match types are excluded because they do not provide
    an explicit feature-match assessment.
    """

    raw_features = set()

    for record in patent_results:

        comparisons = (
            _get_value(record, "comparison", []) or []
        )

        for comparison in comparisons:

            feature = str(
                _get_value(
                    comparison,
                    "product_feature",
                    ""
                ) or ""
            ).strip()

            match_type = str(
                _get_value(
                    comparison,
                    "match_type",
                    ""
                ) or ""
            ).strip().lower()

            if not feature:
                continue

            if not match_type:
                continue

            if match_type == "no match":
                continue

            raw_features.add(feature)

    return raw_features


# ============================================================
# 6.6 BUILD FEATURE MAP
# ============================================================

def build_feature_map(patent_results, product_description, canonical_features=None):
    """
    Returns:

        {
            raw patent feature wording: canonical product feature,
            ...
        }

    Features that cannot be mapped are assigned None.
    """

    raw_features = _collect_raw_features(patent_results)

    if not raw_features:
        return {}

    if not product_description:
        return {}

    try:

        # Reuse an already extracted canonical feature list.
        if canonical_features is None:

            canonical_features = build_canonical_features(
                product_description
            )

        if not canonical_features:
            return {}

        return map_features_to_canonical(
            raw_features,
            canonical_features
        )

    except Exception as e:

        print(
            "Feature consolidation failed. "
            "Unmapped features will be excluded from "
            "feature concentration analysis:",
            e
        )
        return {}


# ============================================================
# 6.7 CALCULATE PATENT ANALYTICS
# ============================================================

def calculate_patent_analytics(
    patent_results,
    product_description=None,
    feature_map=None,
    canonical_features=None
):
    """
    Calculate patent-level and consolidated product-feature
    analytics.

    Main requirements:

    1. Extract all distinct canonical product features.
    2. Include a product feature in the final feature analysis
       only if at least one patent has a qualifying comparison
       mapped to that feature.
    3. Exclude No Match comparisons.
    4. Exclude unmapped patent features.
    5. Count each publication number once per feature and rating.
    6. Retain original patent feature wording and patent details.

    Counts are based on unique publication numbers
    """

    ratings = ["H", "M+", "L", "NR"]

    rating_counts = {
        rating: 0
        for rating in ratings
    }

    unique_patents = {}

    feature_data = defaultdict(
        lambda: {
            "H": set(),
            "M+": set(),
            "L": set(),
            "NR": set(),
            "patent_details": {},
            "original_features": set()
        }
    )

    # --------------------------------------------------------
    # STEP 0: EXTRACT CANONICAL FEATURES
    # --------------------------------------------------------

    if canonical_features is None:

        canonical_features = (
            build_canonical_features(product_description)
            if product_description
            else []
        )

    # --------------------------------------------------------
    # STEP 1: BUILD FEATURE MAP
    # --------------------------------------------------------

    if feature_map is None:

        feature_map = build_feature_map(
            patent_results,
            product_description,
            canonical_features=canonical_features
        )

    # --------------------------------------------------------
    # STEP 2: COLLECT UNIQUE PUBLICATIONS
    # --------------------------------------------------------

    for record in patent_results:

        publication_number = str(
            _get_value(
                record,
                "publication_number",
                ""
            ) or ""
        ).strip()

        if not publication_number:
            continue

        relevance = str(
            _get_value(
                record,
                "relevance",
                "NR"
            ) or "NR"
        ).strip().upper()

        if relevance not in ratings:
            continue

        patent_data = {
            "publication_number": publication_number,
            "title": _get_value(record, "title", ""),
            "relevance": relevance,
            "confidence": _get_value(record, "confidence", 0),
            "rationale": _get_value(record, "rationale", ""),
            "reasoning": _get_value(record, "reasoning", "")
        }

        if publication_number not in unique_patents:

            unique_patents[publication_number] = patent_data

        else:

            existing = unique_patents[publication_number]

            # Replace only with a more complete record having
            # the same rating.
            if (
                existing["relevance"] == relevance
                and not existing.get("rationale")
                and patent_data.get("rationale")
            ):

                unique_patents[publication_number] = patent_data

            elif existing["relevance"] != relevance:

                print(
                    "WARNING: Conflicting relevance ratings "
                    f"for publication {publication_number}. "
                    f"Keeping first rating: {existing['relevance']}; "
                    f"later rating: {relevance}."
                )

    # --------------------------------------------------------
    # STEP 3: COUNT UNIQUE PUBLICATIONS BY RATING
    # --------------------------------------------------------

    for patent in unique_patents.values():

        rating_counts[patent["relevance"]] += 1

    total_patents = len(unique_patents)

    # --------------------------------------------------------
    # STEP 4: CONSOLIDATE PRODUCT FEATURES
    # --------------------------------------------------------

    canonical_lookup = {
        canonicalize_product_feature(feature): feature
        for feature in canonical_features
    }

    for record in patent_results:

        publication_number = str(
            _get_value(
                record,
                "publication_number",
                ""
            ) or ""
        ).strip()

        if publication_number not in unique_patents:
            continue

        # Use the final selected rating for this publication.
        rating = unique_patents[publication_number]["relevance"]

        comparisons = (
            _get_value(record, "comparison", []) or []
        )

        for comparison in comparisons:

            raw_feature = str(
                _get_value(
                    comparison,
                    "product_feature",
                    ""
                ) or ""
            ).strip()

            match_type = str(
                _get_value(
                    comparison,
                    "match_type",
                    ""
                ) or ""
            ).strip()

            if not raw_feature:
                continue

            # A blank match classification is not treated as
            # confirmed feature correspondence.
            if not match_type:
                continue

            # No Match is not evidence of feature correspondence.
            if match_type.lower() == "no match":
                continue

            # ------------------------------------------------
            # MAP TO CANONICAL PRODUCT FEATURE
            # ------------------------------------------------

            mapped_feature = feature_map.get(raw_feature)

            if not mapped_feature:
                continue

            # Ensure the mapped label belongs to the extracted
            # canonical product feature list.
            canonical_feature = canonical_lookup.get(
                canonicalize_product_feature(mapped_feature)
            )

            if not canonical_feature:
                continue

            # ------------------------------------------------
            # COUNT UNIQUE PUBLICATIONS
            # ------------------------------------------------

            feature_data[canonical_feature][rating].add(
                publication_number
            )

            # ------------------------------------------------
            # RETAIN ORIGINAL FEATURE DESCRIPTIONS
            # ------------------------------------------------

            feature_data[canonical_feature][
                "original_features"
            ].add(raw_feature)

            # ------------------------------------------------
            # RETAIN PATENT-LEVEL DETAILS
            # ------------------------------------------------

            patent_details = feature_data[
                canonical_feature
            ]["patent_details"]

            if publication_number not in patent_details:

                patent_details[publication_number] = {
                    "product_features": []
                }

            detail = {
                "product_feature": raw_feature,
                "match_type": match_type,
                "patent_feature": _get_value(
                    comparison,
                    "patent_feature",
                    ""
                ),
                "reasoning": _get_value(
                    comparison,
                    "reasoning",
                    ""
                )
            }

            if detail not in patent_details[
                publication_number
            ]["product_features"]:

                patent_details[publication_number][
                    "product_features"
                ].append(detail)

    # --------------------------------------------------------
    # STEP 5: CALCULATE FEATURE ANALYTICS
    # --------------------------------------------------------

    feature_analytics = []

    for canonical_feature, data in feature_data.items():

        h_count = len(data["H"])
        mplus_count = len(data["M+"])
        l_count = len(data["L"])
        nr_count = len(data["NR"])

        high_relevance_count = h_count + mplus_count

        all_feature_patents = (
            data["H"]
            | data["M+"]
            | data["L"]
            | data["NR"]
        )

        total_feature_patents = len(all_feature_patents)

        # Include only features associated with at least
        # one unique patent.
        if total_feature_patents == 0:
            continue

        h_share = (
            h_count / total_feature_patents * 100
            if total_feature_patents
            else 0
        )

        if h_count:
            highest_rating = "H"

        elif mplus_count:
            highest_rating = "M+"

        elif l_count:
            highest_rating = "L"

        else:
            highest_rating = "NR"

        # Short graph label.
        display_feature = canonical_feature

        if len(display_feature) > 60:

            display_feature = (
                display_feature[:57].rsplit(" ", 1)[0] + "..."
            )

        feature_analytics.append({

            "product_feature": canonical_feature,

            "display_feature": display_feature,

            "H": h_count,

            "M+": mplus_count,

            "L": l_count,

            "NR": nr_count,

            "total_patents": total_feature_patents,

            "high_relevance_count": high_relevance_count,

            "highest_rating": highest_rating,

            "h_share": round(
                h_share,
                2
            ),

            "supporting_publication_numbers": sorted(
                data["H"] | data["M+"]
            ),

            "all_publication_numbers": sorted(
                all_feature_patents
            ),

            "original_feature_variants": sorted(
                data["original_features"]
            ),

            "patent_details": data["patent_details"]

        })

    # --------------------------------------------------------
    # STEP 6: SORT FEATURES
    # --------------------------------------------------------

    feature_analytics.sort(
        key=lambda x: (
            x["high_relevance_count"],
            x["H"],
            x["M+"],
            x["total_patents"]
        ),
        reverse=True
    )

    # --------------------------------------------------------
    # STEP 7: OVERALL RATING PERCENTAGES
    # --------------------------------------------------------

    rating_percentages = {

        rating: round(
            rating_counts[rating] / total_patents * 100,
            2
        ) if total_patents else 0

        for rating in ratings

    }

    # --------------------------------------------------------
    # STEP 8: HIGH-PRIORITY PATENT COUNT
    # --------------------------------------------------------

    high_priority_patents = (
        rating_counts["H"] + rating_counts["M+"]
    )

    high_priority_percentage = (
        high_priority_patents / total_patents * 100
        if total_patents
        else 0
    )

    # --------------------------------------------------------
    # STEP 9: RETURN ANALYTICS
    # --------------------------------------------------------

    return {

        "total_patents": total_patents,
        "rating_counts": rating_counts,
        "rating_percentages": rating_percentages,
        "high_priority_patents": high_priority_patents,
        "high_priority_percentage": round(
            high_priority_percentage,
            2
        ),

        # All extracted features, including those with no patents.
        # Useful for auditing and internal checks.
        "canonical_features": canonical_features,
        "feature_analytics": feature_analytics,
        "patent_records": list(unique_patents.values())

    }




# ============================================================
# JURISDICTION ANALYTICS
# ============================================================

JURISDICTION_NAMES = {
    "US": "United States",
    "IN": "India",
    "EP": "European Patent Office",
    # "WO": "WIPO / International PCT",
    "CN": "China",
    "JP": "Japan",
    "KR": "South Korea",
    "GB": "United Kingdom",
    "DE": "Germany",
    "FR": "France",
    "CA": "Canada",
    "AU": "Australia",
    "BR": "Brazil",
    "MX": "Mexico",
    "RU": "Russia",
    "SG": "Singapore",
    "TW": "Taiwan",
    "HK": "Hong Kong",
    "IL": "Israel",
    "NZ": "New Zealand",
    "ES": "Spain",
    "IT": "Italy",
    "NL": "Netherlands",
    "SE": "Sweden",
    "CH": "Switzerland",
    "LU": "Luxembourg",
    "AT": "Austria",
    "DK": "Denmark",
    "FI": "Finland",
    "NO": "Norway",
    "PL": "Poland",
    "BE": "Belgium",
    "IE": "Ireland",
    "ZA": "South Africa",
    "AE": "United Arab Emirates",
    "TH": "Thailand",
    "MY": "Malaysia",
    "ID": "Indonesia",
    "PH": "Philippines",
    "VN": "Vietnam",
    "TR": "Turkey",
    "AR": "Argentina",
    "CL": "Chile",
    "CO": "Colombia",
    "EG": "Egypt",
    "UA": "Ukraine",
    "EA": "Eurasian Patent Organization",
    "AP": "African Regional Intellectual Property Organization",
    "OA": "African Intellectual Property Organization",
}


def _get_patent_field(record, field, default=None):
    """
    Read a patent field from dictionaries, pandas-like rows or objects.

    Matching ignores case, spaces, underscores and punctuation. This makes
    the Family Members lookup work with common Excel/import column variants.
    """
    return _get_value(record, field, default)


def extract_family_members(value):
    """
    Extract distinct patent publication identifiers from Family Members.

    Supports single/multiple identifiers, comma/semicolon/pipe separated
    strings, multiline strings, lists, tuples, sets and common formatted
    identifiers such as "US 2023/0012345 A1" or "EP-1234567-A1".
    """
    if value is None:
        return []

    try:
        if not isinstance(value, (list, tuple, set, dict)) and pd.isna(value):
            return []
    except (TypeError, ValueError):
        pass

    if isinstance(value, dict):
        raw_text = "\n".join(str(item) for item in value.values())
    elif isinstance(value, (list, tuple, set)):
        raw_text = "\n".join(str(item) for item in value)
    else:
        raw_text = str(value)

    raw_text = raw_text.upper()

    pattern = (
        r"(?<![A-Z0-9])"
        r"([A-Z]{2})\s*[-/]?\s*"
        r"(\d{4,}(?:[-/]\d{2,})*)"
        r"(?:\s*[-/]?\s*([A-Z]{1,3}\d?))?"
        r"(?![A-Z0-9])"
    )

    matches = re.findall(pattern, raw_text)
    publications = []
    seen = set()

    for authority, number, kind_code in matches:
        publication = (
            authority
            + re.sub(r"[-/\s]", "", number)
            + (kind_code or "")
        )
        if publication not in seen:
            publications.append(publication)
            seen.add(publication)

    return publications


def get_jurisdiction_code(publication_number):
    """Extract the two-letter publication authority/jurisdiction code."""
    if publication_number is None:
        return None

    try:
        if pd.isna(publication_number):
            return None
    except (TypeError, ValueError):
        pass

    text = str(publication_number).strip().upper()
    match = re.match(r"^([A-Z]{2})\s*[-/]?\s*\d", text)
    return match.group(1) if match else None


def calculate_jurisdiction_analytics(patent_results):
    """
    Calculate jurisdiction-level screening counts using Family Members.

    Each analyzed source publication is counted once per jurisdiction.
    The source publication itself is always included, so its authority can
    still be displayed when Family Members is blank or missing.

    H/M+ = higher screening concern; L/NR = lower screening concern.
    These are screening categories, not legal-risk conclusions.
    """
    jurisdiction_records = {}
    processed_publications = set()

    for patent in patent_results or []:
        publication_number = str(
            _get_patent_field(patent, "publication_number", "") or ""
        ).strip().upper()

        if not publication_number:
            continue

        relevance = str(
            _get_patent_field(patent, "relevance", "") or ""
        ).strip().upper()

        if relevance not in {"H", "M+", "L", "NR"}:
            continue

        if publication_number in processed_publications:
            continue
        processed_publications.add(publication_number)

        # Case-insensitive lookup accepts Family Members, FAMILY MEMBERS,
        # Family members, family_members, and family-members.
        family_members = _get_patent_field(
            patent,
            "Family Members",
            ""
        )
        family_publications = extract_family_members(family_members)

        # Include the analyzed source publication even if the family field
        # is missing or empty.
        source_publication = re.sub(r"[\s/-]", "", publication_number)
        if source_publication not in family_publications:
            family_publications.append(source_publication)

        jurisdiction_codes = {
            get_jurisdiction_code(member)
            for member in family_publications
        }
        jurisdiction_codes.discard(None)

        for code in jurisdiction_codes:
            if code not in jurisdiction_records:
                jurisdiction_records[code] = {
                    "high": set(),
                    "lower": set(),
                    "family_publications": set(),
                }

            jurisdiction_records[code]["family_publications"].update(
                family_publications
            )

            if relevance in {"H", "M+"}:
                jurisdiction_records[code]["high"].add(publication_number)
            else:
                jurisdiction_records[code]["lower"].add(publication_number)

    jurisdiction_analytics = []

    for code, data in jurisdiction_records.items():
        high_publications = sorted(data["high"])
        lower_publications = sorted(data["lower"])
        total_publications = len(data["high"] | data["lower"])

        jurisdiction_analytics.append({
            "jurisdiction": JURISDICTION_NAMES.get(code, code),
            "country_code": code,
            "high_concern_patents": len(high_publications),
            "lower_concern_patents": len(lower_publications),
            "total_patents": total_publications,
            "high_concern_publication_numbers": high_publications,
            "lower_concern_publication_numbers": lower_publications,
            "family_publication_numbers": sorted(
                data["family_publications"]
            ),
        })

    jurisdiction_analytics.sort(
        key=lambda item: (
            item["high_concern_patents"],
            item["total_patents"]
        ),
        reverse=True
    )

    return {
        "jurisdiction_analytics": jurisdiction_analytics,
        "total_jurisdictions": len(jurisdiction_analytics),
        "jurisdictions_with_high_concern": sum(
            1 for item in jurisdiction_analytics
            if item["high_concern_patents"] > 0
        ),
        "jurisdictions_with_lower_concern": sum(
            1 for item in jurisdiction_analytics
            if item["lower_concern_patents"] > 0
        ),
    }


# ============================================================
# 6.10 GENERATE AI GENERATED RECOMMENDATIONS USING LLM
# ============================================================

def generate_ai_recommendations(
    patent_results,
    product_description
):
    """Generate AI recommendations for the current eight-section structure."""

    analytics = calculate_patent_analytics(
        patent_results,
        product_description=product_description
    )

    jurisdiction_analytics = calculate_jurisdiction_analytics(
        patent_results
    )

    if analytics["total_patents"] == 0:
        raise ValueError(
            "No valid completed patent analysis results were provided."
        )

    feature_summary = []
    for feature in analytics["feature_analytics"]:
        feature_summary.append({
            "product_feature": feature["product_feature"],
            "H_patents": feature["H"],
            "Mplus_patents": feature["M+"],
            "L_patents": feature["L"],
            "NR_patents": feature["NR"],
            "total_associated_patents": feature["total_patents"],
            "supporting_publication_numbers": feature["supporting_publication_numbers"]
        })

    patent_summary = []
    for patent in analytics["patent_records"]:
        publication_number = patent["publication_number"]
        comparison_evidence = {}

        for feature in analytics["feature_analytics"]:
            patent_details = feature["patent_details"].get(publication_number)
            if patent_details:
                comparison_evidence[feature["product_feature"]] = patent_details["product_features"]

        patent_summary.append({
            "publication_number": patent["publication_number"],
            "title": patent["title"],
            "rating": patent["relevance"],
            "confidence": patent["confidence"],
            "rationale": patent["rationale"],
            "reasoning": patent.get("reasoning", ""),
            "comparison_evidence": comparison_evidence
        })

    # Build this once after all patent records have been summarized.
    jurisdiction_summary = [
        {
            "jurisdiction": item["jurisdiction"],
            "country_code": item["country_code"],
            "high_concern_patents": item["high_concern_patents"],
            "lower_concern_patents": item["lower_concern_patents"],
            "total_patents": item["total_patents"],
            "high_concern_publication_numbers":
                item["high_concern_publication_numbers"],
            "lower_concern_publication_numbers":
                item["lower_concern_publication_numbers"],
        }
        for item in jurisdiction_analytics["jurisdiction_analytics"]
    ]

    recommendation_prompt = f"""
You are a senior patent portfolio analyst preparing technical and strategic
recommendations for RelevanceIQ. Use only the supplied product description,
final human-reviewed patent assessments, claim-related comparison evidence,
and portfolio analytics.

PRODUCT DESCRIPTION
{product_description}

PORTFOLIO STATISTICS
Total unique publications: {analytics['total_patents']}
Rating counts: {json.dumps(analytics['rating_counts'], indent=2)}
Rating percentages: {json.dumps(analytics['rating_percentages'], indent=2)}
H + M+ publications: {analytics['high_priority_patents']}
H + M+ portfolio percentage: {analytics['high_priority_percentage']}%

FEATURE-WISE PATENT LANDSCAPE
{json.dumps(feature_summary, indent=2)}

FINAL HUMAN-REVIEWED PATENT RESULTS AND EVIDENCE
{json.dumps(patent_summary, indent=2)}

JURISDICTION-WISE PATENT FAMILY ANALYSIS
{json.dumps(jurisdiction_summary, indent=2)}

The jurisdiction data is derived from the Family Members field.

Interpretation rules:
- H and M+ represent higher screening concern.
- L and NR represent lower screening concern.
- Each analyzed source publication is counted only once per jurisdiction.
- Do not count individual family-member publication numbers as separate
  analyzed patents.
- Use the supplied jurisdiction and publication information only.
- WO represents an international PCT publication authority; it does not
  establish national patent protection in every country.
- EP represents a regional patent system; do not treat it as proof of
  separate granted or enforceable rights in every European country.
- Family membership does not establish that a patent is granted, active,
  enforceable, or in force.
- Do not infer infringement, legal risk, or FTO from jurisdiction counts.
- If the data does not support a meaningful observation, return an empty
  jurisdiction_insights list.

REQUIRED OUTPUT STRUCTURE
Generate content for exactly these eight subsections. Do not create separate
sections for additional investigation, lower-priority portfolio review areas,
or generic AI recommendations.

1. PRODUCT DESCRIPTION & EXECUTIVE SUMMARY
- executive_summary: 3-5 concise sentences summarizing the portfolio, key
  observations, and most important next actions.
- Do not repeat the product description; it is displayed separately.

2. FEATURE-WISE PATENT LANDSCAPE
- This section is calculated from the supplied analytics and rendered as a
  table/chart by the application. Do not reproduce the feature table in the
  generated narrative or create a second list of features.

3. CRITICAL FEATURES & PRIORITIES
- critical_features: identify product features requiring attention.
- Each item must include product_feature, priority (Highest/High/Moderate/Lower),
  analysis, supporting_publication_numbers, technical_importance_score, and
  evidence_strength_score.
- technical_importance_score and evidence_strength_score must be integers
  from 1 to 5 when the supplied evidence supports scoring; use 0 when there
  is insufficient information to assign a defensible score.
- technical_importance_score represents the importance of the feature to
  the product functionality based on the product description.
- evidence_strength_score represents the strength of the available claim-level
  correspondence and supporting evidence, not the number of patents.
- Prioritize based on technical importance, actual claim correspondence,
  evidence strength, and assessment confidence; never use patent counts alone.
- Do not assign a priority merely because a feature has many associated patents.
- Use only actual product feature names from the supplied feature summary.
- Do not duplicate the same feature in multiple entries.

4. DESIGN ALTERNATIVES
- design_alternatives: identify technically plausible alternatives only where
  an actual patent claim limitation provides a reason to explore them.
- Each item must include existing_approach, patent_limitations,
  alternative_approach, technical_rationale, and supporting_publication_numbers.
- Distinguish proposed engineering directions from confirmed design-arounds.
- Do not claim that an alternative avoids infringement or guarantees FTO.
- Do not invent product implementation details that are not supplied. If the
  actual implementation is unknown, state that it requires confirmation.

5. PORTFOLIO INSIGHTS
- portfolio_insights: provide 3-5 distinct portfolio-level observations where
  supported by the data.
- Each item must include title, observation, technical_significance, and
  supporting_publication_numbers.
- Focus on recurring technical approaches, portfolio concentration, and
  meaningful patterns across patents.
- Do not repeat feature priority analysis or simply restate patent counts.
- Do not infer competitor market share, patent ownership trends, or emerging
  technologies unless the supplied data supports them.

 6. JURISDICTION INSIGHTS
- jurisdiction_insights: provide evidence-based observations for jurisdictions
  represented in the supplied Family Members data.
- Each item must include jurisdiction, country_code, high_concern_patents,
  lower_concern_patents, total_patents,
  high_concern_publication_numbers, lower_concern_publication_numbers,
  analysis, and recommended_action.
- Use the supplied jurisdiction summary counts. Do not invent or recalculate
  counts from the individual family-member publication numbers.
- Explain the distribution of H/M+ and L/NR analyzed publications across
  jurisdictions where meaningful.
- Identify jurisdictions with higher screening concentration only when
  supported by the data.
- Recommended actions may include further claim review, legal-status
  verification, national-phase verification, or jurisdiction-specific review.
- Do not describe family members as granted, active, enforceable, or in force
  unless those facts are independently established by the supplied inputs.
- Do not imply that a WO or EP publication automatically establishes
  enforceable rights in every national jurisdiction.
- Return an empty list if the available data does not support a meaningful
  jurisdiction-level observation.

7. STRATEGIC ACTION PLAN
- strategic_actions: provide practical actions based on the preceding findings.
- Each item must include action, priority (High/Medium/Low), timeline
  (Immediate/Short-term/Medium-term), rationale, associated_features,
  supporting_publication_numbers, expected_outcome, and suggested_team.
- Priority and timeline are separate: priority describes importance; timeline
  describes when the activity should be considered.
- Suggested teams may include Patent/Legal, Engineering/R&D, Product, or
  Business Strategy. Do not invent named individuals or dates.
- Consolidate duplicate actions addressing the same underlying issue.

8. FINAL DECISION & GOVERNANCE
- final_assessment: summarize the overall screening position, the main
  considerations, and the next decision steps. Do not provide legal clearance.
- unresolved_uncertainties: list material technical, claim, jurisdiction,
  ownership, or legal-status information that is not established by the inputs.
- Do not invent a final approval, sign-off, legal status, or commercialization
  decision.

CROSS-SECTION RULES
- Use unique publication numbers and ensure each cited publication supports
  the associated observation or recommendation.
- H and M+ are screening indicators, not findings of infringement.
- L and NR must not automatically be described as legally irrelevant.
- Feature-level counts can overlap because one patent may map to multiple
  product features. Overall portfolio counts are based on unique publications.
- Do not combine limitations from separate claims or separate patents into
  an artificial claim.
- Separate established evidence, uncertainty, and proposed actions.
- If a category has insufficient evidence, return an empty list rather than
  fabricating content.
- Keep the output concise, specific, non-repetitive, and evidence-based.

IMPORTANT LIMITATIONS
This is a technical portfolio screening assessment. Do not state that the
product infringes, is free from infringement, or is safe to commercialize.
A complete FTO assessment requires claim interpretation, jurisdiction-specific
analysis, patent-status verification, review of the actual product
implementation, and appropriate legal review.

Return valid JSON only and follow this schema exactly:
{ai_recommendations_parser.get_format_instructions()}
"""

    start = time.time()
    response = llm.invoke([
        SystemMessage(content=(
            "You are an experienced patent portfolio analyst. Produce concise, "
            "evidence-based recommendations in the requested schema. Avoid "
            "repetition between sections and never invent patent evidence, "
            "product implementation details, legal status, or FTO conclusions."
        )),
        HumanMessage(content=recommendation_prompt)
    ])

    print("AI recommendation duration:", time.time() - start)

    try:
        recommendations = ai_recommendations_parser.parse(response.content)
    except Exception as e:
        print("AI RECOMMENDATION PARSING ERROR")
        print(e)
        print(response.content)
        raise

    # Attach calculated jurisdiction data for the dashboard and DOCX report.
    analytics["jurisdiction_analytics"] = (
        jurisdiction_analytics["jurisdiction_analytics"]
    )
    analytics["total_jurisdictions"] = (
        jurisdiction_analytics["total_jurisdictions"]
    )
    analytics["jurisdictions_with_high_concern"] = (
        jurisdiction_analytics["jurisdictions_with_high_concern"]
    )
    analytics["jurisdictions_with_lower_concern"] = (
        jurisdiction_analytics["jurisdictions_with_lower_concern"]
    )

    return analytics, recommendations


# ============================================================
# 6.11 WORD DOCUMENT FORMATTING HELPERS
# ============================================================

def _set_cell_background(cell, color):

    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)

    cell._tc.get_or_add_tcPr().append(shading)


def _format_table_header(table):

    for cell in table.rows[0].cells:

        _set_cell_background(cell, "071426")

        for paragraph in cell.paragraphs:

            for run in paragraph.runs:

                run.font.bold = True
                run.font.color.rgb = RGBColor(255, 255, 255)


def _add_dataframe_style_table(
    document,
    headers,
    rows
):

    table = document.add_table(
        rows=1,
        cols=len(headers)
    )

    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for index, header in enumerate(headers):

        table.rows[0].cells[index].text = str(header)

    _format_table_header(table)

    for row in rows:

        cells = table.add_row().cells

        for index, value in enumerate(row):

            cells[index].text = str(value)

            cells[index].vertical_alignment = (
                WD_CELL_VERTICAL_ALIGNMENT.CENTER
            )

    return table


# ============================================================
# 6.12 GENERATE PATENT ANALYTICS GRAPHS
# ============================================================

def create_feature_concentration_figure(analytics):
    """
    Generate the feature-wise patent concentration chart.

    Only patent-supported canonical features are included.
    """

    features = analytics["feature_analytics"]

    if not features:
        return None

    names = [
        textwrap.fill(
            item["display_feature"],
            width=38
        )
        for item in features
    ]

    series = [
        ("H", "#1f77b4"),
        ("M+", "#ff7f0e"),
        ("L", "#2ca02c"),
        ("NR", "#d62728")
    ]

    fig, ax = plt.subplots(
        figsize=(
            9,
            max(3.5, 0.75 * len(names) + 1.5)
        )
    )

    y = np.arange(len(names))
    left = np.zeros(len(names), dtype=int)

    for key, color in series:

        values = np.array(
            [
                item[key]
                for item in features
            ],
            dtype=int
        )

        ax.barh(
            y,
            values,
            left=left,
            label=key,
            color=color
        )

        left += values

    max_total = int(left.max()) if len(left) else 0
    max_total = max(max_total, 1)

    # Whole-number X-axis intervals.
    ax.xaxis.set_major_locator(
        MultipleLocator(1)
    )

    ax.set_xlim(
        0,
        max_total + 1
    )

    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()

    ax.grid(
        axis="x",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.set_xlabel("Number of Unique Publications")
    ax.set_ylabel("Product Features")

    ax.set_title(
        "Patent Concentration Across Product Features",
        fontweight="bold"
    )

    ax.legend(
        title="Relevance Rating",
        loc="lower right"
    )

    fig.tight_layout()

    return fig


def _create_recommendation_charts(analytics):
    """Generate the patent relevance donut and feature-wise stacked bar chart
    as PNG buffers (used by the Word report)."""
    chart_images = {}
    counts = analytics["rating_counts"]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ratings = ["H", "M+", "L", "NR"]
    values = [counts.get(rating, 0) for rating in ratings]

    if sum(values) > 0:
        wedges, _, _ = ax.pie(
            values,
            labels=ratings,
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.78,
            wedgeprops={"width": 0.38, "edgecolor": "white"}
        )
        ax.set_title("Patent Relevance Distribution", fontweight="bold")
        ax.legend(wedges, ratings, title="Relevance", loc="center left", bbox_to_anchor=(1, 0.5))
    else:
        ax.text(0.5, 0.5, "No patent data", ha="center", va="center")
        ax.axis("off")

    fig.tight_layout()
    image_buffer = BytesIO()
    fig.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight")
    image_buffer.seek(0)
    chart_images["rating"] = image_buffer
    plt.close(fig)

    feature_fig = create_feature_concentration_figure(analytics)
    if feature_fig is not None:
        image_buffer = BytesIO()
        feature_fig.savefig(image_buffer, format="png", dpi=180, bbox_inches="tight")
        image_buffer.seek(0)
        chart_images["features"] = image_buffer
        plt.close(feature_fig)

    return chart_images


# ============================================================
# 6.13 GENERATE PATENT ANALYTICS WORD REPORT
# ============================================================

def generate_ai_recommendations_report(
    patent_results,
    product_description,
    analytics=None,
    recommendations=None
):
    """Generate a DOCX report using the current eight-subsection structure."""

    if analytics is None or recommendations is None:
        analytics, recommendations = generate_ai_recommendations(
            patent_results,
            product_description
        )

    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)

    styles = document.styles
    styles["Normal"].font.name = "Arial"
    styles["Normal"].font.size = Pt(9)
    styles["Title"].font.name = "Arial"
    styles["Title"].font.size = Pt(24)
    styles["Title"].font.bold = True
    styles["Title"].font.color.rgb = RGBColor(7, 20, 38)
    styles["Heading 1"].font.color.rgb = RGBColor(7, 20, 38)
    styles["Heading 2"].font.color.rgb = RGBColor(16, 45, 75)

    def add_bullets(items, empty_message="No evidence-supported items were identified."):
        if items:
            for item in items:
                document.add_paragraph(str(item), style="List Bullet")
        else:
            document.add_paragraph(empty_message)

    def add_publications(publications):
        pubs = sorted(set(publications or []))
        document.add_paragraph(
            "Supporting publications: " + (", ".join(pubs) if pubs else "Not specified")
        )

    # Cover/title
    title = document.add_heading("RelevanceIQ", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = document.add_paragraph("AI Recommendations")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if subtitle.runs:
        subtitle.runs[0].bold = True

    # 1. Overview
    document.add_heading("1. OVERVIEW", level=1)
    document.add_heading("1.1 Product Description & Executive Summary", level=2)
    document.add_heading("Product Description", level=3)
    document.add_paragraph(product_description or "No product description was provided.")

    document.add_heading("Portfolio Overview", level=3)
    _add_dataframe_style_table(
        document,
        ["Metric", "Count", "Portfolio Percentage"],
        [
            [rating, analytics["rating_counts"].get(rating, 0),
             f'{analytics["rating_percentages"].get(rating, 0)}%']
            for rating in ["H", "M+", "L", "NR"]
        ] + [["Total", analytics["total_patents"], "100.0%"]]
    )
    document.add_paragraph(
        f'H + M+ patents: {analytics["high_priority_patents"]} '
        f'({analytics["high_priority_percentage"]}%)'
    )
    document.add_heading("Executive Summary", level=3)
    document.add_paragraph(recommendations.executive_summary)
    charts = _create_recommendation_charts(analytics)
    if "rating" in charts:
        document.add_picture(charts["rating"], width=Inches(5.7))

    # 2. Technical Analysis
    document.add_heading("2. TECHNICAL ANALYSIS", level=1)
    document.add_heading("2.1 Feature-wise Patent Landscape", level=2)
    document.add_paragraph(
        "The following distribution is based on unique publication numbers within "
        "each product feature. A patent may be associated with more than one feature; "
        "therefore, feature-level counts may overlap and should not be summed to "
        "derive the total portfolio size."
    )

    feature_rows = []
    for feature in analytics["feature_analytics"]:
        feature_rows.append([
            feature["display_feature"], feature["H"], feature["M+"],
            feature["L"], feature["NR"], feature["total_patents"]
        ])
    if feature_rows:
        _add_dataframe_style_table(
            document,
            ["Product Feature", "H", "M+", "L", "NR", "Total Associated Patents"],
            feature_rows
        )
    else:
        document.add_paragraph("No qualifying product-feature associations were identified.")

    if "features" in charts:
        document.add_picture(charts["features"], width=Inches(6.5))

    document.add_heading("2.2 Critical Features & Priorities", level=2)
    if recommendations.critical_features:
        for item in recommendations.critical_features:
            document.add_heading(item.product_feature, level=3)
            document.add_paragraph(f"Priority: {item.priority}")
            document.add_paragraph(f"Justification: {item.analysis}")
            add_publications(item.supporting_publication_numbers)
    else:
        document.add_paragraph("No critical product features were identified from the available evidence.")

    # 3. Strategic Insights
    document.add_heading("3. STRATEGIC INSIGHTS", level=1)
    document.add_heading("3.1 Design Alternatives", level=2)
    document.add_paragraph(
        "The alternatives below are potential engineering directions for evaluation. "
        "They are not confirmed design-arounds and do not establish non-infringement."
    )
    if recommendations.design_alternatives:
        for index, item in enumerate(recommendations.design_alternatives, start=1):
            document.add_heading(f"Potential Alternative {index}", level=3)
            document.add_paragraph(f"Existing approach: {item.existing_approach}")
            document.add_paragraph(f"Patent-related limitations: {item.patent_limitations}")
            document.add_paragraph(f"Proposed alternative: {item.alternative_approach}")
            document.add_paragraph(f"Technical rationale: {item.technical_rationale}")
            add_publications(item.supporting_publication_numbers)
    else:
        document.add_paragraph("No evidence-supported design alternatives were identified.")

    document.add_heading("3.2 Portfolio Insights", level=2)
    if recommendations.portfolio_insights:
        for item in recommendations.portfolio_insights:
            document.add_heading(item.title, level=3)
            document.add_paragraph(f"Observation: {item.observation}")
            document.add_paragraph(f"Technical significance: {item.technical_significance}")
            add_publications(item.supporting_publication_numbers)
    else:
        document.add_paragraph("No distinct portfolio-level insights were identified.")

    document.add_heading("3.3 Jurisdiction Insights", level=2)

    document.add_paragraph(
        "This section summarizes the geographic distribution of analyzed "
        "patent publications using the Family Members field. Counts represent "
        "unique analyzed source publications associated with each jurisdiction, "
        "rather than the number of individual family-member publication numbers."
    )

    jurisdiction_rows = []

    for item in analytics.get("jurisdiction_analytics", []):

        jurisdiction_rows.append([
            item["jurisdiction"],
            item["country_code"],
            item["total_patents"],
            item["high_concern_patents"],
            item["lower_concern_patents"],
        ])

    if jurisdiction_rows:

        _add_dataframe_style_table(
            document,
            [
                "Jurisdiction",
                "Code",
                "Total",
                "H / M+",
                "L / NR",
            ],
            jurisdiction_rows
        )

    else:
        document.add_paragraph(
            "No jurisdiction information was available from the supplied "
            "Family Members data."
        )

    document.add_heading("AI-Generated Jurisdiction Assessments", level=3)

    jurisdiction_insights = _recommendation_list(
        recommendations.jurisdiction_insights
    )

    if jurisdiction_insights:

        for item in jurisdiction_insights:

            document.add_heading(
                f"{item.jurisdiction} ({item.country_code})",
                level=3
            )

            document.add_paragraph(
                f"H / M+ analyzed publications: {item.high_concern_patents}"
            )

            document.add_paragraph(
                f"L / NR analyzed publications: {item.lower_concern_patents}"
            )

            document.add_paragraph(
                f"Analysis: {item.analysis}"
            )

            document.add_paragraph(
                f"Recommended action: {item.recommended_action}"
            )

            add_publications(
                item.high_concern_publication_numbers
                + item.lower_concern_publication_numbers
            )

    else:
        document.add_paragraph(
            "No separate AI-generated jurisdiction assessments were identified."
        )

    document.add_paragraph(
        "Important: Family membership and publication in a jurisdiction "
        "do not establish grant, current legal status, enforceability, or "
        "freedom to operate in that jurisdiction."
    )   

    # 4. Decision & Reporting
    document.add_heading("4. DECISION & REPORTING", level=1)
    document.add_heading("4.1 Strategic Action Plan", level=2)
    if recommendations.strategic_actions:
        action_rows = []
        for item in recommendations.strategic_actions:
            action_rows.append([
                item.action,
                item.priority,
                item.expected_outcome
            ])
        _add_dataframe_style_table(
            document,
            ["Recommended Action", "Priority", "Expected Outcome"],
            action_rows
        )
        for index, item in enumerate(recommendations.strategic_actions, start=1):
            document.add_heading(f"Action {index}: {item.action}", level=3)
            document.add_paragraph(f"Rationale: {item.rationale}")
            document.add_paragraph(
                "Associated features: " + (", ".join(item.associated_features) or "Not specified")
            )
            add_publications(item.supporting_publication_numbers)
    else:
        document.add_paragraph("No specific strategic actions were generated from the available evidence.")

    document.add_heading("4.2 Final Decision", level=2)
    document.add_heading("Overall Assessment", level=3)
    document.add_paragraph(recommendations.final_assessment)

    document.add_heading("Unresolved Uncertainties", level=3)
    add_bullets(recommendations.unresolved_uncertainties)

    # Methodology and limitations retained as a report note, not a separate
    # recommendation subsection.
    document.add_heading("Methodology & Limitations", level=1)
    document.add_paragraph(
        "This report consolidates final human-reviewed RelevanceIQ patent assessments. "
        "Overall portfolio counts are based on unique publication numbers. Feature-level "
        "counts may overlap because one patent can be associated with multiple product "
        "features. H and M+ ratings are screening indicators of technical correspondence, "
        "not findings of infringement. L and NR ratings do not independently establish "
        "the absence of legal risk. The analysis is limited to the supplied product "
        "description, patent records, claims, and portfolio coverage. A complete FTO "
        "assessment requires claim interpretation, jurisdiction-specific analysis, "
        "patent-status verification, review of the actual product implementation, "
        "and appropriate legal review."
    )

    output = BytesIO()
    document.save(output)
    output.seek(0)
    print("AI Recommendations report generated successfully.")
    return output


# ============================================================
# 7. STREAMLIT AI RECOMMENDATIONS DASHBOARD
# ============================================================

def _recommendation_value(record, key, default=None):
    """Read a field from a Pydantic model or dictionary."""
    if isinstance(record, dict):
        return record.get(key, default)
    return getattr(record, key, default)


def _recommendation_list(value):
    """Return a safe list for optional recommendation fields."""
    return value if isinstance(value, (list, tuple)) else []


def _render_publication_list(publications):
    publications = sorted({
        str(item).strip()
        for item in (publications or [])
        if str(item).strip()
    })
    if publications:
        st.caption("Supporting publications: " + ", ".join(publications))
    else:
        st.caption("Supporting publications: Not specified in the available evidence.")


def _render_notice(text):
    """
    Notice box with its own explicit colors, so the text is readable in
    both light and dark Streamlit themes (st.warning inherits a dark
    background in dark theme, which hides the dark text).
    """
    st.markdown(
        f"<div style='background:#FFF4D6; border:1px solid #F4D58D; "
        f"border-left:5px solid #F5A623; border-radius:8px; "
        f"padding:12px 16px; margin:12px 0 24px 0; "
        f"color:#4a3b00; font-size:0.92rem;'>"
        f"{text}</div>",
        unsafe_allow_html=True,
    )


def _render_recommendation_card(title, body, priority=None, publications=None):
    """Consistent card layout for evidence-backed recommendations."""
    with st.container(border=True):
        heading_cols = st.columns([4, 1]) if priority else [st.container()]
        with heading_cols[0]:
            st.markdown(f"**{title}**")
        if priority:
            with heading_cols[1]:
                st.markdown(f"`{priority}`")
        if body:
            st.write(body)
        _render_publication_list(publications)


def _resolve_recommendation_inputs(patent_results=None, product_description=None):
    """
    Resolve inputs passed by app.py or stored in the existing Streamlit
    session. Explicit arguments always take precedence.
    """
    if patent_results is None:
        for key in (
            "final_results",
            "approved_results",
            "portfolio_results",
            "portfolio_results_by_index",
            "results",
        ):
            candidate = st.session_state.get(key)
            if isinstance(candidate, list) and candidate:
                patent_results = candidate
                break

    if product_description is None:
        for key in (
            "product_description",
            "patent_search_product_description",
            "current_product_description",
        ):
            candidate = st.session_state.get(key)
            if isinstance(candidate, str) and candidate.strip():
                product_description = candidate
                break

    # Some RelevanceIQ workflows store the reviewed records by portfolio index.
    if isinstance(patent_results, dict):
        current_index = st.session_state.get("current_index", 0)
        if current_index in patent_results:
            patent_results = patent_results[current_index]
        elif str(current_index) in patent_results:
            patent_results = patent_results[str(current_index)]
        else:
            # Use the first non-empty result list only when no current index matches.
            patent_results = next(
                (
                    value for value in patent_results.values()
                    if isinstance(value, list) and value
                ),
                [],
            )

    return patent_results or [], product_description or ""


def _render_executive_summary(
    analytics,
    recommendations,
    product_description,
):
    st.title("Product Description & Executive Summary")
    st.caption(
        "Overview of the analyzed product, patent portfolio, and the most "
        "important findings from the human-reviewed assessment."
    )

    with st.container(border=True):
        st.subheader("Product Description")
        st.write(product_description or "No product description is available.")

    st.subheader("Portfolio Overview")
    counts = analytics["rating_counts"]
    percentages = analytics["rating_percentages"]

    metric_cols = st.columns(5)
    metric_cols[0].metric("Total Patents", analytics["total_patents"])
    for column, rating in zip(metric_cols[1:], ["H", "M+", "L", "NR"]):
        column.metric(
            rating,
            counts.get(rating, 0),
            f"{percentages.get(rating, 0):.1f}%",
        )

    # The findings box is sized to fit its text (no scrolling); the donut
    # chart is then drawn to exactly the same height.
    summary_text = recommendations.executive_summary or ""
    est_lines = max(1, -(-len(summary_text) // 78))  # ceil(len / chars per line)
    CARD_HEIGHT = max(320, est_lines * 32 + 56)
    chart_height_in = (CARD_HEIGHT - 40) / 100  # figure is rendered at 100 dpi

    left, right = st.columns([1, 1.2])

    with left:
        st.subheader("Patent Relevance Distribution")
        with st.container(border=True, height=CARD_HEIGHT):
            pairs = [
                (rating, counts.get(rating, 0))
                for rating in ["H", "M+", "L", "NR"]
                if counts.get(rating, 0) > 0
            ]
            if pairs:
                fig, ax = plt.subplots(figsize=(5.2, chart_height_in))
                ax.pie(
                    [value for _, value in pairs],
                    labels=[rating for rating, _ in pairs],
                    autopct="%1.1f%%",
                    startangle=90,
                    pctdistance=0.78,
                    wedgeprops={"width": 0.38, "edgecolor": "white"},
                )
                fig.tight_layout()
                # native size, so it fits inside the fixed-height box
                st.pyplot(fig, use_container_width=False)
                plt.close(fig)
            else:
                st.info("No patent data available.")

    with right:
        st.subheader("Key Executive Findings")
        with st.container(border=True, height=CARD_HEIGHT):
            st.write(recommendations.executive_summary)

    st.subheader("Top Recommended Actions")
    actions = _recommendation_list(recommendations.strategic_actions)
    if actions:
        # Show the most important three to five actions, without reproducing
        # the full action plan on the landing page.
        priority_order = {"High": 0, "Medium": 1, "Low": 2}
        top_actions = sorted(
            actions,
            key=lambda item: priority_order.get(
                _recommendation_value(item, "priority", "Low"), 3
            ),
        )[:5]

        for index, action in enumerate(top_actions, start=1):
            _render_recommendation_card(
                f"{index}. {_recommendation_value(action, 'action', 'Recommended action')}",
                _recommendation_value(action, "rationale", ""),
                _recommendation_value(action, "priority", None),
                _recommendation_value(
                    action, "supporting_publication_numbers", []
                ),
            )
    else:
        st.info("No evidence-supported actions were generated.")


def _render_feature_landscape(analytics):
    st.title("Feature-wise Patent Landscape")
    st.caption(
        "Patent distribution and technical associations across the product's "
        "identified technical features."
    )

    features = analytics["feature_analytics"]
    if not features:
        st.info("No qualifying product-feature and patent associations were identified.")
        return

    st.subheader("Product Feature Identification")
    st.dataframe(
        [
            {
                "Product Feature": item["product_feature"],
                "H": item["H"],
                "M+": item["M+"],
                "L": item["L"],
                "NR": item["NR"],
                "Total Associated Patents": item["total_patents"],
            }
            for item in features
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Feature-wise Patent Distribution")
    figure = create_feature_concentration_figure(analytics)
    if figure is not None:
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

    st.subheader("Feature-wise Comparison")
    names = [
        textwrap.fill(item["display_feature"], width=40)
        for item in features
    ]
    totals = [item["total_patents"] for item in features]
    comparison_fig, comparison_ax = plt.subplots(
        figsize=(8, max(2.5, 0.5 * len(names) + 1))
    )
    comparison_ax.barh(names, totals, color="#2474B5")
    comparison_ax.invert_yaxis()
    comparison_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    comparison_ax.set_xlabel("Total Associated Patents")
    comparison_ax.grid(axis="x", linestyle="--", alpha=0.3)
    comparison_ax.set_axisbelow(True)
    comparison_fig.tight_layout()
    st.pyplot(comparison_fig, use_container_width=True)
    plt.close(comparison_fig)

    selected_feature = st.selectbox(
        "Select a product feature to inspect",
        options=[item["product_feature"] for item in features],
        key="ai_rec_selected_feature",
    )
    selected = next(
        item for item in features
        if item["product_feature"] == selected_feature
    )

    with st.container(border=True):
        st.markdown(f"**{selected['product_feature']}**")
        cols = st.columns(5)
        for col, label in zip(cols, ["H", "M+", "L", "NR", "Total"]):
            value = (
                selected["total_patents"]
                if label == "Total"
                else selected[label]
            )
            col.metric(label, value)

        st.caption(
            "Feature-level patent counts can overlap because one publication "
            "may be associated with multiple product features."
        )

        patent_details = selected.get("patent_details", {})
        if patent_details:
            with st.expander("View associated patents and claim-comparison evidence"):
                for publication, details in patent_details.items():
                    st.markdown(f"**{publication}**")
                    for evidence in details.get("product_features", []):
                        st.write(
                            f"- Product feature: {evidence.get('product_feature', '')}"
                        )
                        st.write(
                            f"  Match type: {evidence.get('match_type', '')}"
                        )
                        st.write(
                            f"  Patent feature: {evidence.get('patent_feature', '')}"
                        )
                        if evidence.get("reasoning"):
                            st.write(
                                f"  Evidence: {evidence.get('reasoning')}"
                            )


def _render_critical_features(recommendations):
    st.title("Critical Features & Priorities")
    st.caption(
        "Product features requiring attention based on technical importance, "
        "patent relevance, and available claim-level evidence."
    )

    items = _recommendation_list(recommendations.critical_features)
    if not items:
        st.info("No critical features were identified from the available evidence.")
        return

    priority_order = {
        "Highest": 0,
        "High": 1,
        "Moderate": 2,
        "Lower": 3,
    }
    sorted_items = sorted(
        items,
        key=lambda item: priority_order.get(
            _recommendation_value(item, "priority", "Lower"), 4
        ),
    )

    priority_counts = {key: 0 for key in priority_order}
    for item in sorted_items:
        priority = _recommendation_value(item, "priority", "Lower")
        if priority in priority_counts:
            priority_counts[priority] += 1

    st.subheader("Priority Distribution")
    cols = st.columns(4)
    for col, priority in zip(
        cols, ["Highest", "High", "Moderate", "Lower"]
    ):
        col.metric(priority, priority_counts[priority])

    st.subheader("Ranked Product Features")
    for item in sorted_items:
        _render_recommendation_card(
            _recommendation_value(item, "product_feature", "Product feature"),
            _recommendation_value(item, "analysis", ""),
            _recommendation_value(item, "priority", "Not classified"),
            _recommendation_value(
                item, "supporting_publication_numbers", []
            ),
        )


def _render_design_alternatives(recommendations):
    st.title("Design Alternatives")
    st.caption(
        "Potential engineering approaches for consideration in response to "
        "patent-related technical limitations."
    )

    items = _recommendation_list(recommendations.design_alternatives)
    if not items:
        st.info("No evidence-supported design alternatives were identified.")
        return

    _render_notice(
        "These are potential engineering directions for evaluation. They are "
        "not confirmed design-arounds and do not establish non-infringement or FTO."
    )

    for index, item in enumerate(items, start=1):
        with st.container(border=True):
            st.subheader(f"Potential Alternative {index}")
            st.markdown("**Patent-related technical limitations**")
            st.write(_recommendation_value(item, "patent_limitations", "Not specified"))
            existing_col, alternative_col = st.columns(2)
            with existing_col:
                st.markdown("**Existing product approach**")
                st.write(
                    _recommendation_value(
                        item, "existing_approach", "Requires confirmation"
                    )
                )
            with alternative_col:
                st.markdown("**Proposed design alternative**")
                st.write(
                    _recommendation_value(
                        item, "alternative_approach", "Not specified"
                    )
                )
            st.markdown("**Technical rationale**")
            st.write(_recommendation_value(item, "technical_rationale", "Not specified"))
            _render_publication_list(
                _recommendation_value(
                    item, "supporting_publication_numbers", []
                )
            )


def _render_portfolio_insights(recommendations, analytics=None):
    st.title("Portfolio Insights")
    st.caption(
        "Broader technical patterns and areas of concentration across the "
        "analyzed patent portfolio."
    )

    if analytics and analytics.get("feature_analytics"):
        feature_rows = analytics["feature_analytics"]
        st.subheader("Technical Concentration Across Product Features")
        labels = [item["display_feature"] for item in feature_rows]
        rating_matrix = np.array([
            [item["H"], item["M+"], item["L"], item["NR"]]
            for item in feature_rows
        ])
        fig, ax = plt.subplots(
            figsize=(8, max(3.5, 0.55 * len(labels) + 1.2))
        )
        heatmap = ax.imshow(rating_matrix, aspect="auto")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["H", "M+", "L", "NR"])
        ax.set_xlabel("Patent Relevance Rating")
        ax.set_title("Feature-wise Patent Relevance Heatmap")
        fig.colorbar(heatmap, ax=ax, label="Unique publications")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.subheader("Patent Concentration by Product Feature")
        concentration = sorted(
            feature_rows,
            key=lambda item: item["total_patents"],
            reverse=True,
        )
        try:
            import plotly.express as px

            treemap_data = [
                {
                    "Product Feature": item["display_feature"],
                    "Associated Patents": item["total_patents"],
                }
                for item in concentration
            ]
            treemap = px.treemap(
                treemap_data,
                path=["Product Feature"],
                values="Associated Patents",
                title="Patent Concentration Across Product Features",
            )
            st.plotly_chart(treemap, use_container_width=True)
        except ImportError:
            st.bar_chart({
                item["display_feature"]: item["total_patents"]
                for item in concentration
            }, horizontal=True)
            st.caption(
                "Install plotly to display the treemap; a horizontal bar chart "
                "is shown as a fallback."
            )

    items = _recommendation_list(recommendations.portfolio_insights)
    if not items:
        st.info("No distinct portfolio-level insights were identified.")
        return

    for index, item in enumerate(items, start=1):
        _render_recommendation_card(
            f"{index}. {_recommendation_value(item, 'title', 'Portfolio observation')}",
            (
                f"**Observation:** {_recommendation_value(item, 'observation', '')}\n\n"
                f"**Technical significance:** "
                f"{_recommendation_value(item, 'technical_significance', '')}"
            ),
            publications=_recommendation_value(
                item, "supporting_publication_numbers", []
            ),
        ) 


def _render_jurisdiction_heatmap(items):
    """Heatmap of the Jurisdiction-wise Summary table."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    labels = []
    for item in items:
        name = item["jurisdiction"]
        code = item["country_code"]
        labels.append(code if name == code else f"{name} ({code})")

    columns = [
        # title, field, colour scale (low -> high)
        ("H / M+", "high_concern_patents", ["#FFF3EE", "#F4512A"]),
        ("L / NR", "lower_concern_patents", ["#EEF4FB", "#2474B5"]),
        ("Total", "total_patents", ["#F1F2F4", "#5B6573"]),
    ]

    figure = make_subplots(
        rows=1,
        cols=len(columns),
        shared_yaxes=True,
        horizontal_spacing=0.015,
    )

    for position, (title, field, scale) in enumerate(columns, start=1):

        values = [[item[field]] for item in items]
        top_value = max([row[0] for row in values] + [1])

        figure.add_trace(
            go.Heatmap(
                z=values,
                x=[title],
                y=labels,
                text=values,
                texttemplate="%{text}",
                textfont={"size": 15},
                colorscale=[[0.0, scale[0]], [1.0, scale[1]]],
                zmin=0,
                zmax=top_value,
                xgap=3,
                ygap=3,
                showscale=False,
                hovertemplate=(
                    "%{y}<br>" + title + ": %{z}<extra></extra>"
                ),
            ),
            row=1,
            col=position,
        )

    figure.update_xaxes(
        side="top",
        showgrid=False,
        automargin=True,
        tickfont={"size": 14, "color": "#10243c"},
    )
    figure.update_yaxes(
        autorange="reversed",
        showgrid=False,
        automargin=True,
        tickfont={"size": 13, "color": "#10243c"},
    )

    figure.update_layout(
        height=max(280, 46 * len(labels) + 110),
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#10243c"},
    )

    st.plotly_chart(figure, use_container_width=True, theme=None)

def _render_jurisdiction_insights(analytics, recommendations):
    st.title("Jurisdiction Insights")
    st.caption(
        "Geographic distribution of analyzed patent publications based on "
        "the Family Members data."
    )

    items = analytics.get("jurisdiction_analytics", [])

    if not items:
        st.info(
            "No jurisdiction information could be extracted. "
            "Check whether the patent records contain a populated "
            "'Family Members' field."
        )
        return

    total_jurisdictions = analytics.get(
        "total_jurisdictions",
        len(items)
    )

    high_jurisdictions = analytics.get(
        "jurisdictions_with_high_concern",
        0
    )

    lower_jurisdictions = analytics.get(
        "jurisdictions_with_lower_concern",
        0
    )

    st.subheader("Jurisdiction Overview")

    metric_cols = st.columns(3)

    metric_cols[0].metric(
        "Jurisdictions Identified",
        total_jurisdictions
    )

    metric_cols[1].metric(
        "With H / M+ Publications",
        high_jurisdictions
    )

    metric_cols[2].metric(
        "With L / NR Publications",
        lower_jurisdictions
    )

    _render_notice(
        "These counts represent unique analyzed source publications "
        "associated with each jurisdiction. They are technical screening "
        "indicators, not findings of infringement or confirmation of "
        "granted, active, or enforceable patent rights."
    )

    st.subheader("Patent Distribution by Jurisdiction")

    chart_data = pd.DataFrame([
        {
            "Jurisdiction": item["jurisdiction"],
            "H / M+": item["high_concern_patents"],
            "L / NR": item["lower_concern_patents"],
        }
        for item in items
    ])

    chart_data = chart_data.set_index("Jurisdiction")

    st.bar_chart(
        chart_data,
        horizontal=True,
        color=["#F4512A", "#2474B5"],
        stack=True,
        use_container_width=True,
    )

    st.subheader("Jurisdiction-wise Summary")
    _render_jurisdiction_heatmap(items)

    st.dataframe(
        [
            {
                "Jurisdiction": item["jurisdiction"],
                "Code": item["country_code"],
                "Total Publications": item["total_patents"],
                "H / M+": item["high_concern_patents"],
                "L / NR": item["lower_concern_patents"],
            }
            for item in items
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Explore a Jurisdiction")

    selected_code = st.selectbox(
        "Select a jurisdiction",
        options=[item["country_code"] for item in items],
        format_func=lambda code: next(
            (
                f"{item['jurisdiction']} ({code})"
                for item in items
                if item["country_code"] == code
            ),
            code,
        ),
        key="ai_rec_selected_jurisdiction",
    )

    selected = next(
        item for item in items
        if item["country_code"] == selected_code
    )

    detail_cols = st.columns(3)

    detail_cols[0].metric(
        "Total Analyzed Publications",
        selected["total_patents"]
    )

    detail_cols[1].metric(
        "H / M+",
        selected["high_concern_patents"]
    )

    detail_cols[2].metric(
        "L / NR",
        selected["lower_concern_patents"]
    )

    with st.container(border=True):
        st.markdown(
            f"**{selected['jurisdiction']} ({selected_code})**"
        )

        high_publications = selected[
            "high_concern_publication_numbers"
        ]

        lower_publications = selected[
            "lower_concern_publication_numbers"
        ]

        high_col, lower_col = st.columns(2)

        with high_col:
            st.markdown("**H / M+ publications**")

            if high_publications:
                for publication in high_publications:
                    st.write(f"- {publication}")
            else:
                st.caption("No H / M+ publications identified.")

        with lower_col:
            st.markdown("**L / NR publications**")

            if lower_publications:
                for publication in lower_publications:
                    st.write(f"- {publication}")
            else:
                st.caption("No L / NR publications identified.")

    # Display AI-generated observations for the selected jurisdiction.
    ai_items = _recommendation_list(
        recommendations.jurisdiction_insights
    )

    selected_insight = next(
        (
            item for item in ai_items
            if _recommendation_value(
                item, "country_code", ""
            ) == selected_code
        ),
        None,
    )

    st.subheader("AI-Generated Jurisdiction Assessment")

    if selected_insight:
        with st.container(border=True):
            st.markdown(
                f"**{_recommendation_value(selected_insight, 'jurisdiction', selected['jurisdiction'])}**"
            )

            st.write(
                _recommendation_value(
                    selected_insight,
                    "analysis",
                    "No additional analysis provided.",
                )
            )

            st.markdown("**Recommended Action**")

            st.write(
                _recommendation_value(
                    selected_insight,
                    "recommended_action",
                    "No specific action provided.",
                )
            )
    else:
        st.info(
            "No separate AI-generated observation was returned for "
            "this jurisdiction."
        )

def _render_strategic_action_plan(recommendations):
    st.title("Strategic Action Plan")
    st.caption("Recommended activities organized by priority.")

    actions = _recommendation_list(recommendations.strategic_actions)
    if not actions:
        st.info("No specific strategic actions were generated from the available evidence.")
        return

    priority_filter = st.multiselect(
        "Filter by priority",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="ai_rec_action_priority_filter",
    )
    priority_order = {"High": 0, "Medium": 1, "Low": 2}

    filtered = [
        action for action in actions
        if _recommendation_value(action, "priority", "Low") in priority_filter
    ]
    filtered.sort(
        key=lambda action: priority_order.get(
            _recommendation_value(action, "priority", "Low"), 3
        )
    )

    st.subheader("Strategic Roadmap")
    roadmap_cols = st.columns(3)
    for col, level in zip(roadmap_cols, ["High", "Medium", "Low"]):
        level_actions = [
            action for action in filtered
            if _recommendation_value(action, "priority", "") == level
        ]
        with col:
            st.markdown(f"**{level} Priority**")
            if level_actions:
                for roadmap_action in level_actions:
                    st.markdown(
                        "- " + _recommendation_value(
                            roadmap_action, "action", "Recommended action"
                        )
                    )
            else:
                st.caption("No actions assigned.")

    st.subheader("Action Details")
    for index, action in enumerate(filtered, start=1):
        with st.container(border=True):
            st.markdown(
                f"**{index}. {_recommendation_value(action, 'action', 'Action')}**"
            )
            st.markdown(
                "**Priority:** "
                f"`{_recommendation_value(action, 'priority', 'Not specified')}`"
            )
            st.markdown("**Reason for recommendation**")
            st.write(_recommendation_value(action, "rationale", ""))
            st.markdown("**Associated product features**")
            st.write(
                ", ".join(
                    _recommendation_value(action, "associated_features", [])
                    or []
                ) or "Not specified"
            )
            st.markdown("**Expected outcome**")
            st.write(_recommendation_value(action, "expected_outcome", ""))
            _render_publication_list(
                _recommendation_value(
                    action, "supporting_publication_numbers", []
                )
            )


def _render_final_decision(recommendations):
    st.title("Final Decision")
    st.caption(
        "Consolidated assessment, outstanding uncertainties and recommended "
        "next steps from the analyzed portfolio."
    )

    st.subheader("Overall Assessment")
    with st.container(border=True):
        st.write(recommendations.final_assessment)

    st.subheader("Outstanding Uncertainties")
    uncertainties = _recommendation_list(
        recommendations.unresolved_uncertainties
    )
    if uncertainties:
        for item in uncertainties:
            st.markdown(f"- {item}")
    else:
        st.success(
            "No unresolved uncertainties were explicitly returned by the AI. "
            "This does not replace independent verification."
        )

    _render_notice(
        "The AI output is a technical portfolio screening aid. Final FTO and "
        "commercialization decisions require appropriate claim, jurisdiction, "
        "legal-status, product-implementation, and legal review."
    )


# ============================================================
# DECK-STYLE AI RECOMMENDATIONS PAGE
# ============================================================

AI_REC_SECTIONS = [
    ("OVERVIEW", "Product Description & Executive Summary",
     "Start with the portfolio snapshot, then drill into the features behind it."),
    ("TECHNICAL ANALYSIS", "Feature-wise Patent Landscape",
     "Feature-level counts overlap; one patent can map to several features."),
    ("TECHNICAL ANALYSIS", "Critical Features & Priorities",
     "Priority reflects technical importance and claim-level evidence, not patent counts alone."),
    ("STRATEGIC INSIGHTS", "Design Alternatives",
     "These are engineering directions to evaluate, not confirmed design-arounds."),
    ("STRATEGIC INSIGHTS", "Portfolio Insights",
     "Look for recurring technical approaches rather than raw patent counts."),
     ("STRATEGIC INSIGHTS", "Jurisdiction Insights",
     "Explore the geographic distribution of patent families and analyzed publications."),
    ("DECISION & REPORTING", "Strategic Action Plan",
     "Actions are grouped by priority so the most important work is clear."),
    ("DECISION & REPORTING", "Final Decision",
     "This is a screening aid and is not legal clearance or an FTO opinion."),
]

AI_REC_SHORT_LABELS = [
    "Executive Summary",
    "Feature Landscape",
    "Critical Features",
    "Design Alternatives",
    "Portfolio Insights",
    "Jurisdiction Insights",
    "Strategic Action Plan",
    "Plan Ahead",
]

AI_REC_CSS = """
<style>
.ai-pill {display:inline-block; background:#FFF3E0; color:#B45309;
    border:1px solid #F4B96B; border-radius:20px; padding:6px 14px;
    font-size:0.8rem; font-weight:700; letter-spacing:.04em;}
.ai-nav-head {font-weight:700; color:#F4512A; font-size:0.75rem;
    letter-spacing:.06em; padding:14px 0 4px 0;}
.ai-counter {text-align:center; font-weight:700; padding-top:6px;
    font-family:monospace; color:#10243c;}
.ai-keypoint {background:#FFF8E1; border:1px solid #F4D58D;
    border-radius:8px; padding:10px 16px; margin-top:10px;
    font-size:0.9rem; color:#4a3b00;}
.ai-keypoint b {background:#F5A623; color:#fff; border-radius:4px;
    padding:2px 8px; margin-right:10px; font-size:0.75rem;}

/* metric cards: white card with readable dark text */
div[data-testid="stMetric"] {background:#FFFFFF;
    border:1px solid #E2E5E9; border-radius:10px; padding:12px;}
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color:#10243c !important;
}

/* metric percentage + arrow: orange to match the layout */
div[data-testid="stMetricDelta"] {
    color:#F4512A !important;
    background-color:#FFF0EB !important;
}
div[data-testid="stMetricDelta"] svg,
div[data-testid="stMetricDeltaIcon-Up"],
div[data-testid="stMetricDeltaIcon-Down"],
div[data-testid="stMetricDeltaIcon"] {
    display:none !important;
}
div[data-testid="stMetricDelta"]::before {
    content:"▲";
    font-size:0.6rem;
    margin-right:5px;
    color:#F4512A;
}
div[data-testid="stMetricDelta"] div,
div[data-testid="stMetricDelta"] p {
    color:#F4512A !important;
}

/* alert boxes: light background so the dark text is always readable */
div[data-testid="stAlert"],
div[data-testid="stAlert"] > div {
    background-color: #FFF4D6 !important;
    border: 1px solid #F4D58D !important;
}
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] li,
div[data-testid="stAlert"] [data-testid="stMarkdownContainer"] * {
    color: #1f2937 !important;
}

/* section navigation: inactive = white, active = orange */
[class*="st-key-ai_rec_nav_"] button[data-testid="stBaseButton-secondary"],
[class*="st-key-ai_rec_nav_"] button[kind="secondary"] {
    background:#FFFFFF !important; color:#10243c !important;
    border:1px solid #D5DAE1 !important;
}
[class*="st-key-ai_rec_nav_"] button[data-testid="stBaseButton-primary"],
[class*="st-key-ai_rec_nav_"] button[kind="primary"] {
    background:#F4512A !important; color:#FFFFFF !important;
}

/* keep the top bar clear of the fixed app header */
div[data-testid="stMainBlockContainer"],
section.main .block-container {
    padding-top: 3.2rem !important;
}

/* compact navigation panel: every section visible without scrolling */


/* Sticky AI Recommendations navigation panel */
.st-key-ai_rec_navbox {
    position: fixed !important;

    top: 70px !important;
    left: 5.3vw !important;

    width: 18.3rem !important;
    max-height: calc(100vh - 90px) !important;

    overflow-y: auto !important;
    overflow-x: hidden !important;

    background: #FFFFFF !important;
    border: 1px solid #E2E5E9 !important;
    border-radius: 12px !important;

    padding: 0.7rem 0.7rem 0.8rem 0.7rem !important;

    z-index: 9999 !important;
    box-sizing: border-box !important;
}

.st-key-ai_rec_navbox [data-testid="stVerticalBlock"] { gap:0.3rem !important; }
.st-key-ai_rec_navbox button {
    min-height:2rem !important; padding:0.15rem 0.6rem !important;
}
.st-key-ai_rec_navbox button p {
    font-size:0.82rem !important; line-height:1.25 !important; margin:0 !important;
}
[class*="st-key-ai_rec_nav_"] button {
    justify-content:flex-start !important; text-align:left !important;
}
[class*="st-key-ai_rec_nav_"] button p { text-align:left !important; }
.ai-nav-title {
    font-weight:800; color:#10243c; font-size:0.8rem;
    letter-spacing:.05em; padding:10px 0 0 2px;
}
.ai-nav-head {
    font-weight:700; color:#F4512A; font-size:0.66rem;
    letter-spacing:.07em; padding:6px 0 0 2px;
}
.ai-nav-hr { border:none; border-top:1px solid #E2E5E9; margin:4px 0; }

/* left-aligned nav button text */
[class*="st-key-ai_rec_nav_"] button > div,
[class*="st-key-ai_rec_nav_"] button [data-testid="stMarkdownContainer"] {
    width:100% !important; justify-content:flex-start !important;
    text-align:left !important;
}
.st-key-ai_rec_regen { margin-top:auto; padding-top:10px; }

/* compact prev/next buttons */
.st-key-ai_rec_prev button, .st-key-ai_rec_next button {
    min-height:2.1rem !important; padding:0.2rem 0.6rem !important;
}
</style>
"""


def _ai_rec_go_to(index):
    st.session_state.ai_rec_idx = max(0, min(index, len(AI_REC_SECTIONS) - 1))


def _ai_rec_close():
    st.session_state.show_ai_recommendations = False


def render_ai_recommendations_page(
    patent_results=None,
    product_description=None,
):
    """
    Deck-style AI Recommendations page: section navigation on the left,
    one section per 'slide' on the right, with prev/next controls on top.
    Opened from the AI Recommendations button after results are approved.
    """
    import hashlib

    results, description = _resolve_recommendation_inputs(
        patent_results=patent_results,
        product_description=product_description,
    )

    st.markdown(AI_REC_CSS, unsafe_allow_html=True)

    # Category labels (OVERVIEW, TECHNICAL ANALYSIS, ...) are drawn as a
    # ::before label on the first button of each group, so they always take
    # up real space and can never be overlapped by the buttons.
    _label_css = []
    _seen = None
    for _i, (_cat, _n, _k) in enumerate(AI_REC_SECTIONS):
        if _cat != _seen:
            _top_pad = 20 if _i == 0 else 8
            _label_css.append(
                f'.st-key-ai_rec_nav_{_i}::before {{'
                f'content:"{_cat}"; display:block; font-weight:700; '
                f'font-size:0.66rem; letter-spacing:.07em; color:#F4512A; '
                f'padding:{_top_pad}px 0 4px 2px; line-height:1.2;}}'
            )
            _seen = _cat
    st.markdown(
        "<style>" + "\n".join(_label_css) + "</style>",
        unsafe_allow_html=True,
    )

    if not results or not description.strip():
        st.warning("Final patent results and the product description are required.")
        st.button("← Back to Results", on_click=_ai_rec_close)
        return

    # Generate once per source dataset; moving between sections reuses it.
    # Include Family Members and assessment/evidence fields so edits to
    # jurisdiction data cannot reuse a stale recommendations bundle.
    signature_data = []

    for record in results:
        signature_data.append({
            "publication_number": _get_value(
                record, "publication_number", ""
            ),
            "relevance": _get_value(record, "relevance", ""),
            "confidence": _get_value(record, "confidence", ""),
            "rationale": _get_value(record, "rationale", ""),
            "reasoning": _get_value(record, "reasoning", ""),
            "family_members": _get_patent_field(
                record, "Family Members", ""
            ),
            "comparison": _get_value(record, "comparison", []),
        })

    signature_payload = (
        description
        + "|"
        + json.dumps(
            signature_data,
            sort_keys=True,
            default=str,
            ensure_ascii=True,
        )
    )

    signature = hashlib.sha256(
        signature_payload.encode("utf-8")
    ).hexdigest()

    bundle = st.session_state.get("ai_recommendations_bundle")
    if bundle is None or bundle.get("source_signature") != signature:
        with st.spinner(
            "Analyzing the approved patent portfolio and generating recommendations..."
        ):
            try:
                analytics, recommendations = generate_ai_recommendations(
                    results, description
                )
            except Exception as exc:
                st.error(f"Unable to generate AI Recommendations: {exc}")
                st.button("← Back to Results", on_click=_ai_rec_close)
                return
        bundle = {
            "analytics": analytics,
            "recommendations": recommendations,
            "source_signature": signature,
            "report_bytes": None,
        }
        st.session_state.ai_recommendations_bundle = bundle

    analytics = bundle["analytics"]
    recommendations = bundle["recommendations"]

    idx = st.session_state.setdefault("ai_rec_idx", 0)
    idx = max(0, min(idx, len(AI_REC_SECTIONS) - 1))
    category, title, key_point = AI_REC_SECTIONS[idx]

    nav_col, main_col = st.columns([1, 3.6], gap="medium")

    # ---------------- LEFT: navigation ----------------
    with nav_col:
        try:
            nav_box = st.container(key="ai_rec_navbox")
        except TypeError:  # older Streamlit without container keys
            nav_box = st.container()

        with nav_box:
            st.button(
                "← Back to Results",
                use_container_width=True,
                key="ai_rec_back",
                on_click=_ai_rec_close,
            )
            st.markdown(
                "<div class='ai-nav-title'>AI RECOMMENDATIONS</div>",
                unsafe_allow_html=True,
            )

            for i, (cat, name, _) in enumerate(AI_REC_SECTIONS):
                st.button(
                    f"{i + 1}.  {AI_REC_SHORT_LABELS[i]}",
                    key=f"ai_rec_nav_{i}",
                    use_container_width=True,
                    type="primary" if i == idx else "secondary",
                    on_click=_ai_rec_go_to,
                    args=(i,),
                )

            if st.button("Regenerate", use_container_width=True, key="ai_rec_regen"):
                st.session_state.ai_recommendations_bundle = None
                st.rerun()

            # Build the Word report once and cache it in the bundle.
            if bundle["report_bytes"] is None:
                try:
                    bundle["report_bytes"] = generate_ai_recommendations_report(
                        results,
                        description,
                        analytics=analytics,
                        recommendations=recommendations,
                    ).getvalue()
                except Exception as exc:
                    st.warning(f"DOCX report could not be prepared: {exc}")
            if bundle["report_bytes"]:
                st.download_button(
                    "Download DOCX Report",
                    data=bundle["report_bytes"],
                    file_name="RelevanceIQ_AI_Recommendations.docx",
                    mime=(
                        "application/vnd.openxmlformats-officedocument."
                        "wordprocessingml.document"
                    ),
                    use_container_width=True,
                    key="ai_rec_download_docx",
                )

    # ---------------- RIGHT: "slide" ----------------
    with main_col:
        top = st.columns([3, 1, 1.6, 1])
        top[0].markdown(
            f"<span class='ai-pill'>Section: {category}</span>",
            unsafe_allow_html=True,
        )
        top[1].button(
            "← Prev",
            key="ai_rec_prev",
            disabled=idx == 0,
            use_container_width=True,
            on_click=_ai_rec_go_to,
            args=(idx - 1,),
        )
        top[2].markdown(
            f"<div class='ai-counter'>Section {idx + 1} of {len(AI_REC_SECTIONS)}</div>",
            unsafe_allow_html=True,
        )
        top[3].button(
            "Next →",
            key="ai_rec_next",
            disabled=idx == len(AI_REC_SECTIONS) - 1,
            use_container_width=True,
            on_click=_ai_rec_go_to,
            args=(idx + 1,),
        )

        renderers = [
            lambda: _render_executive_summary(
                analytics, recommendations, description
            ),
            lambda: _render_feature_landscape(analytics),
            lambda: _render_critical_features(recommendations),
            lambda: _render_design_alternatives(recommendations),
            lambda: _render_portfolio_insights(
                recommendations, analytics
            ),
            lambda: _render_jurisdiction_insights(
                analytics, recommendations
            ),
            lambda: _render_strategic_action_plan(recommendations),
            lambda: _render_final_decision(recommendations),
        ]

        with st.container(border=True):
            renderers[idx]()

        st.markdown(
            f"<div class='ai-keypoint'><b>KEY POINT</b>{key_point}</div>",
            unsafe_allow_html=True,
        )
