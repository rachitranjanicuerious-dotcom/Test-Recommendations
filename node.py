from collections import defaultdict
from matplotlib.ticker import MultipleLocator
from io import BytesIO
import json
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
import time
from typing import Literal
from state import RelevanceState
import pandas as pd
from llm import llm
from pathlib import Path

# Few-shot examples file
FEW_SHOT_FILE = Path(__file__).parent / "Few_shot_examples.xlsx"
def load_few_shot_examples():
    df = pd.read_excel(FEW_SHOT_FILE)

    examples = []

    for _, row in df.iterrows():
        example = f"""
============================================================
FEW-SHOT CALIBRATION EXAMPLE
============================================================

PRODUCT DESCRIPTION: 
{row["Product Description"]}

PATENT:
Publication Number: {row["Publication Number"]}
Title: {row["title"]}

ABSTRACT:
{row["Abstract"]}

INDEPENDENT CLAIMS:
{row["Independent Claims"]}

ALL CLAIMS:
{row["All Claims"]}

HUMAN-ANNOTATED RELEVANCE RATING:
{row["Relevance Rating"]}

============================================================
"""
        examples.append(example)
    return "\n".join(examples)

#-----------------------------------------------------------
# Project few shot examples
#------------------------------------------------------------

def load_project_few_shot_examples(state : RelevanceState):

    uploaded_examples = state.get("project_few_shot_examples")

    if not uploaded_examples:
        return ""

    records = json.loads(uploaded_examples) 
    df = pd.DataFrame(records)

    examples = []

    for _, row in df.iterrows():

        title = row.get("Title" , row.get("title" , ""))

        example = f"""

        Publication Number:
        {row.get("Publication Number", "")}

        Title:
        {title}

        Abstract:
        {row.get("Abstract", "")}

        Independent Claims:
        {row.get("Independent Claims", "")}

        All Claims:
        {row.get("All Claims", "")}

        Human Relevance Rating:
        {row.get("Relevance Rating", "")}
        """

        examples.append(example)

    return "\n".join(examples)


# 1. PRODUCT FEATURE EXTRACTION
# ============================================================
class FeatureExtraction(BaseModel):
    primary_features: list[str]
    secondary_features: list[str]

feature_parser = PydanticOutputParser(
    pydantic_object=FeatureExtraction
)

# 2. PATENT FEATURE EXTRACTION
# ============================================================
def extract_patent_features(state: RelevanceState):
    
    prompt = f"""
You are a highly experienced patent analyst performing an FTO
(Freedom-to-Operate) technical analysis.

Your task is to extract the CORE TECHNICAL FEATURES from the patent claims.

The purpose is to identify the technical limitations that define
the claimed invention while preserving the actual claim hierarchy.

Extract core technical features from the patent claims.

SOURCE PRIORITY:
1. Independent Claims — identify core mandatory limitations.
2. All Claims — identify additional dependent-claim limitations.

Classify every extracted technical feature into PRIMARY or SECONDARY.

PRIMARY FEATURES:
- Core technical components.
- Required technical mechanisms.
- Features defining the core claimed combination.

SECONDARY FEATURES:
- Additional technical limitations.
- Additional mechanisms or processing steps.
- Specific configurations or arrangements.
- Other technical limitations introduced by dependent claims.

IMPORTANT:
A dependent-claim limitation must NOT be treated as a mandatory
limitation of the independent claim.

Example:
Claim 1 = A + B + C
Claim 2 = Claim 1 + D

D is required for Claim 2, but not for Claim 1.

Rules:
- Do not infer claim limitations.
- Do not convert abstract/specification disclosure into claim
  limitations.
- Keep features concise.
- One feature per list item.

{feature_parser.get_format_instructions()}

PUBLICATION NUMBER:
{state["publication_number"]}

TITLE:
{state["title"]}

ABSTRACT:
{state["abstract"]}

INDEPENDENT CLAIMS:
{state["independent_claims"]}
      
ALL CLAIMS:
{state["all_claims"]}
"""

    start = time.time()
    response = llm.invoke(
        [HumanMessage(content=prompt)]
    )
    print(
        "Patent feature extraction duration:",
         time.time() - start
    )
    try:
        result = feature_parser.parse(response.content)
    except Exception as e:
        print("=" * 80)
        print("PATENT FEATURE PARSING ERROR")
        print(e)
        print(response.content)

        state["primary_patent_features"] = []
        state["secondary_patent_features"] = []

        return state

    state["primary_patent_features"] = result.primary_features
    state["secondary_patent_features"] = result.secondary_features

    return state

# 3. OUTPUT SCHEMAS
# ===========================================================

class FeatureMatch(BaseModel):
    product_feature: str
    patent_feature: str
    match_type: Literal[
        "Exact Match",
        "Equivalent Match",
        "Partial Match",
        "No Match"
    ]

    reasoning: str

class DetailedAnalysisOutput(BaseModel):
    comparisons: list[FeatureMatch]
    relevance: Literal["H", "M+", "L", "NR"]
    rationale: str
    reasoning : str
    confidence: int = Field(ge=0, le=100)

class FrameworkOnlyOutput(BaseModel):
    relevance_framework_only: Literal["H", "M+", "L", "NR"]
    rationale_framework_only: str
    reasoning_framework_only : str
    confidence_framework_only: int = Field(ge=0, le=100)

detailed_parser = PydanticOutputParser(
    pydantic_object=DetailedAnalysisOutput
)

framework_parser = PydanticOutputParser(
    pydantic_object=FrameworkOnlyOutput
)

# ============================================================
# 4. FTO INSTRUCTIONS
# ============================================================

COMMON_FTO_INSTRUCTIONS = """
You are an experienced patent analyst performing a technical
Freedom-to-Operate (FTO) relevance screening.

The purpose of this analysis is to determine the technical relevance
and potential claim correspondence between the product and the patent claims.

This is a technical screening assessment only. It is NOT a legal
conclusion regarding infringement, validity, enforceability, or finals
Freedom to Operate.

============================================================
FEW-SHOT CALIBRATION EXAMPLES
============================================================

The following are human-annotated examples.

Use these examples to calibrate the H / M+ / L decision boundary.
Do not copy their conclusions blindly. 

Compare the technical
relationship in each example with the current product and patent.

General Few-Shot Examples ({few_shot_examples}): 
Generalized examples of product descriptions, corresponding patent claims, and their relevance ratings. 

Project-Specific Examples ({project_examples}):
Product-specific examples containing the particular product description, corresponding patent claims, and relevance ratings. These guide the model's assessment based on the specific product's technical context.

============================================================
CLAIM-CENTRIC FTO ANALYSIS
============================================================

FTO analysis must be based primarily on the PATENT CLAIMS.

Analyze the strongest relevant patent claims individually.

Do not determine relevance from:
- the patent title, the abstract, the general technical field, specification-only disclosure;
- a simple count of matching product features.


============================================================
CLAIM AS A COMPLETE COMBINATION
============================================================

Each claim must be evaluated as the complete combination of its
required limitations.

Do not select a few matching limitations from a claim while ignoring
other material limitations.

At the same time, do not automatically treat every difference in
wording, terminology, or implementation as a material missing
limitation.

Determine which limitations materially define the claimed technical
invention.

============================================================
CLAIM DEPENDENCY
============================================================

Preserve the actual claim hierarchy.
An independent claim contains its own mandatory limitations.

A dependent claim includes:
- all limitations of its parent claim; and
- the additional limitations introduced by the dependent claim.

Example:
Claim 1 = A + B + C
Claim 2 = Claim 1 + D

D is mandatory for Claim 2.
D is NOT a mandatory limitation of Claim 1.

Therefore:
- do not transfer dependent-claim limitations to the parent claim;
- do not use a dependent-claim limitation to downgrade an otherwise relevant independent claim;
- evaluate dependent claims separately.

============================================================
NEVER CREATE A HYPOTHETICAL CLAIM
============================================================

Never combine limitations from separate claims to create a claim that
does not actually exist.

For example, do not take:
- A + B from Claim 1;
- C from Claim 3; and
- D from Claim 5

and treat A+B+C+D as one claimed combination.

Every relevance conclusion must be traceable to an actual claim.
============================================================
PRODUCT EVIDENCE CLASSIFICATION
============================================================

For each important claim limitation, classify the product evidence as:

A. CONFIRMED PRESENT
The product description explicitly supports the limitation or clearly
describes a corresponding technical mechanism.

B. NOT DISCLOSED / UNCERTAIN
The product description does not provide enough information to
determine whether the limitation is present.

This includes situations where:
- the product description is silent;
- the implementation is not described;
- terminology differs and correspondence cannot be conclusively
  established; or
- the available product description is incomplete.

C. CONFIRMED ABSENT / INCOMPATIBLE

The product description affirmatively indicates that:
- the product does not have the limitation;
- the product cannot satisfy the limitation; or
- the product uses a materially different technical mechanism that is
  incompatible with the claimed limitation.

CRITICAL RULE:
NOT DISCLOSED / UNCERTAIN is NOT the same as CONFIRMED ABSENT /
INCOMPATIBLE.

Do not infer absence solely because a limitation is not mentioned or is routine.

============================================================
DO NOT INVENT PRODUCT FEATURES
============================================================
Do not infer or invent product features that are not supported by the
product description.

Therefore:
No evidence of a feature
→ NOT DISCLOSED / UNCERTAIN.

Affirmative evidence contradicting the feature
→ potentially CONFIRMED ABSENT / INCOMPATIBLE.

============================================================
MATERIAL CLAIM LIMITATIONS
============================================================

A claim limitation is material when it materially defines the claimed
technical invention or the required technical combination.

Potentially material limitations include:
- a required technical component;
- a required technical mechanism;
- a required processing step;
- a required control relationship;
- a required physical arrangement;
- a required technical constraint

Do not automatically treat the following as material differences:
- terminology;
- naming;
- ordinary contextual language;
- field labels;
- routine implementation details;
- unspecified implementation details; or
- additional product features that are not required by the claim.

Materiality must be determined from the actual claim language and the
product's described technical operation.

============================================================
TECHNICAL EQUIVALENCE
============================================================
Different terminology does not automatically mean different technology.

Where appropriate, treat a product feature as technically equivalent
when it performs substantially the same technical function, through
substantially the same technical mechanism, to achieve substantially
the same technical result.

Use technical equivalence carefully.

Do NOT infer equivalence merely because:
- the purpose is similar;
- the products operate in the same field;
- the result is broadly similar

Technical equivalence is a technical analytical concept only.
Do not make or imply a legal Doctrine of Equivalents or infringement
conclusion.

============================================================
IMPORTANT : EXTRA PRODUCT FEATURES
============================================================

Additional product features do not reduce relevance merely because
they are not present in the patent claim.

For example:
Claim = A + B + C
Product = A + B + C + D + E

D and E do not by themselves make the claim less relevant.

The analysis should focus on whether the product corresponds to
the claimed technical combination. The product can have additional features, the anlysis has to be on whether the claimed patent features are in the product.

============================================================
CLAIM-BY-CLAIM ANALYSIS PROCESS
============================================================

For each candidate claim:

Step 1:
Read the complete claims.

Step 2:
Identify its mandatory limitations.

Step 3:
Preserve its independent/dependent claim relationship.

Step 4:
Identify its core technical concept.

Step 5:
Map the product's technical functionality against the important
claim limitations.

Step 6:
Classify important product evidence as:

- CONFIRMED PRESENT;
- NOT DISCLOSED / UNCERTAIN; or
- CONFIRMED ABSENT / INCOMPATIBLE.

Step 7:
Determine whether any confirmed absent limitation is material to the
claimed technical invention.

Step 8:
Consider technical equivalence where justified.

Step 9:
Determine the technical relevance of the actual claim.

Step 10:
Compare the strongest relevant patent claims when necessary.

============================================================
DEPENDENT CLAIM CALIBRATION
============================================================

- If an independent claim substantially corresponds to the product,
evaluate that independent claim based on its own limitations.
- Do not downgrade the independent claim merely because a dependent claim
introduces an additional limitation that is absent or uncertain.
- For a dependent claim, however, all parent limitations plus the
dependent limitation must be considered.

============================================================
STRONGEST CLAIM PRINCIPLE
============================================================

Identify the strongest 1–3 patent claims relevant to the product.

The final rating should be based primarily on the strongest meaningful
claim-to-product correspondence.

A single highly relevant  claim can be sufficient to make the
patent highly relevant when the applicable rating framework supports
that conclusion.

============================================================
NO FEATURE COUNTING
============================================================

Do not use a numerical feature-match score as the rating mechanism.

For example:
"8 out of 10 features match, therefore H"
is not valid FTO reasoning.

Instead evaluate:
- the patent claims;
- the complete claimed combination;
- the materiality of limitations;
- the core technical concept; and
- the strength of the product-to-claim correspondence.

============================================================
FTO VS LEGAL CONCLUSION
============================================================

This analysis identifies technical relevance and potential claim
correspondence.

Do not conclude that:
- the product infringes;
- the product does not infringe;
- the patent is valid;
- the patent is invalid;

Use technical screening language such as:
- technically relevant;
- potentially corresponding;
- substantial technical overlap;
- material distinction;

============================================================
CONFIDENCE
============================================================

Confidence represents certainty in the assigned rating, NOT the
strength of relevance.

Consider:

1. Is there sufficient evidence supporting the rating?
2. Is a neighboring rating reasonably possible?
3. Are important claim limitations ambiguous?
4. Is the product description incomplete?
5. Could another reasonable patent analyst disagree?

90–100:
Strong evidence and little reasonable disagreement.
75–89:
Well supported with some uncertainty.
50–74:
Plausible, but a neighboring rating is reasonably possible.
25–49:
Material ambiguity or incomplete evidence.
0–24:
Insufficient evidence to confidently distinguish the rating.

Confidence may be high or low for any rating.

============================================================
RATIONALE
============================================================

The rationale must be exactly 2–3 sentences.
It must be based on specific facts from the product and patent.

The rationale must:
- identify the relevant actual claim or claimed subject matter;
- identify the relevant product functionality;
- explain the technical correspondence;
- identify important material distinctions where supported;
- distinguish uncertainty from confirmed absence;

Avoid generic statements such as:

"The patent is relevant because it relates to similar technology."

Do not invent facts.

============================================================
IMPORTANT : CHARACTER AND ENCODING REQUIREMENTS
============================================================

The rationale MUST contain ASCII characters only.

Use only:
A-Z, a-z, 0-9, spaces, and:
. , : ; ' " - / ( ) [ ] + = % &

Allowed characters are ONLY:
A-Z, a-z, 0-9, space, and:
. , : ; ' " - / ( ) [ ] + = % &

Do NOT output:
- Greek or other Unicode characters
- Smart quotes or curly apostrophes
- En dash or em dash
- Superscripts or subscripts
- Mathematical symbols
- Unicode arrows
- HTML or Markdown
- Bullet characters
- Non-ASCII punctuation
- Any corrupted encoding such as:
  Î²
  â€™
  â€“
  Ã©
  Â°

IMPORTANT:
This requirement applies to EVERY generated text field, including:
- rationale
- reasoning
- rationale_framework_only
- reasoning_framework_only

If any character is outside the allowed ASCII set, replace it with the closest ASCII equivalent.

Before returning the rationale, verify that it contains ONLY ASCII
characters and exactly 2–3 sentences.
============================================================
REASONING INSTRUCTIONS:
============================================================

The reasoning field explains why the final relevance rating is M+ or L under the applicable rating framework.

If the final relevance rating is H:
- Return an empty string "" for the reasoning field.

If the final relevance rating is NR 
- Return an empty string "" for the reasoning field.

If the final relevance rating is M+ or L:
- Identify the specific actual claim limitation(s) or claim-related distinction that prevents the reference from receiving an H rating under the applicable rating framework.
- Explain specifically what is missing, not disclosed, uncertain, or materially different in the product compared with the relevant claim.
- Do not combine limitations from separate claims.
- Do not treat a limitation from a dependent claim as a limitation of the independent claim.
- Focus on mandatory claim limitations rather than merely optional or disclosed features.
- The reasoning must be specific to the actual patent claims and the product evidence.

For M+ or L, the reasoning must clearly answer:
"What specific claim limitation or claim-related distinction is responsible for this rating?"

"""

def build_common_fto_system_prompt(
    few_shot_examples,
    project_examples
):
    return (
        COMMON_FTO_INSTRUCTIONS
        .replace("{few_shot_examples}", few_shot_examples)
        .replace("{project_examples}", project_examples)
    )

# ============================================================
# 5. FINAL ANALYSIS
# ============================================================

def final_analysis(state: RelevanceState):

    few_shot_examples = load_few_shot_examples()

     # Additional optional project-specific examples
    project_examples = load_project_few_shot_examples(state)

    # if project_examples:

    # The common FTO instructions + few-shot examples -- System Message
    common_fto_system_prompt = build_common_fto_system_prompt(
    few_shot_examples,
    project_examples
)

    # ========================================================
    # FRAMEWORK-ONLY FTO ANALYSIS
    # =======================================================
    
    framework_prompt = f"""
You are an experienced Patent Analyst.    
You are performing the FRAMEWORK-ONLY FTO RELEVANCE ANALYSIS.

The common FTO methodology, claim rules, confidence rules, and
few-shot calibration examples are already provided in the system
message. Apply them exactly.

For determining the rating, use the definitions of relevance ratings only provided by the user.
============================================================
RELEVANCE FRAMEWORK
============================================================

The user has provided the following relevance framework:

{state["relevance_framework"]}

After completing the FTO analysis, use this user-provided
framework to calibrate the final H / M+ / L / NR rating.

The user-provided framework determines the meaning and conditions suitable to
H, M+, L, NR for this analysis.

Do not invent or use a different rating framework.
============================================================
ANALYSIS INDEPENDENCE
============================================================
Perform the complete claim-centric FTO analysis required by the common
FTO methodology before assigning the Framework-Only rating.

Do not downgrade H merely because a minor, routine, contextual, or
implementation-specific product limitation is not explicitly stated.

============================================================
INPUTS
============================================================

PRODUCT DESCRIPTION:
{state["product_description"]}

PRIMARY PRODUCT FEATURES:
{state["primary_product_features"]}

SECONDARY PRODUCT FEATURES:
{state["secondary_product_features"]}

============================================================
PATENT
============================================================

Publication Number:
{state["publication_number"]}

Title:
{state["title"]}

Abstract:
{state["abstract"]}

INDEPENDENT CLAIMS:
{state["independent_claims"]}

ALL CLAIMS:
{state["all_claims"]}

PRIMARY PATENT FEATURES:
{state["primary_patent_features"]}

SECONDARY PATENT FEATURES:
{state["secondary_patent_features"]}

============================================================
ANALYSIS TASK
============================================================

Identify the strongest core technical claims relevant to the product.

Perform the complete claim analysis according to the FTO
methodology described.

Then apply the USER-PROVIDED RELEVANCE FRAMEWORK to determine the
final rating.

The final rating must be:

H
M+
L
NR

============================================================
RATIONALE
============================================================

Write exactly 2–3 sentences as per the RATIONALE INSTRUCTIONS given in common_fto_instructions.

The rationale must be specific to the actual product and patent.

Do not make a legal infringement, validity, enforceability, or final
FTO conclusion.

============================================================
OUTPUT
============================================================

Return:

1. relevance_framework_only
2. rationale_framework_only
3. confidence_framework_only
4. reasoning_framework_only

Return ONLY valid JSON.

{framework_parser.get_format_instructions()}
"""

    try:

        start = time.time()

        framework_response = llm.invoke(
            [
                SystemMessage(content=common_fto_system_prompt),
                HumanMessage(content=framework_prompt),
            ],
            prompt_cache_key="relevanceiq-fto-common-v1",
            prompt_cache_retention="24h",
        )

        print(
            "Framework only duration:",
            time.time() - start
        )

        try:
            cache_read = (
                framework_response.usage_metadata
                .get("input_token_details", {})
                .get("cache_read", 0)
            )
            print(
                "Framework analysis cached input tokens:",
                cache_read
            )
        except Exception:
            pass

        framework_result = framework_parser.parse(
            framework_response.content
        )

        # Keep the original Framework-Only result unchanged.
        state["relevance_framework_only"] = (
            framework_result.relevance_framework_only
        )

        state["rationale_framework_only"] = (
            framework_result.rationale_framework_only
        )

        state["confidence_framework_only"] = (
            framework_result.confidence_framework_only
        )

        state["reasoning_framework_only"] = (
            framework_result.reasoning_framework_only
        )

    except Exception as e:

        print("=" * 80)
        print("FRAMEWORK-ONLY PARSING ERROR")
        print(e)

        try:
            print(framework_response.content)
        except Exception:
            pass

        state["relevance_framework_only"] = "error"
        state["rationale_framework_only"] = ""
        state["confidence_framework_only"] = 0
        state["reasoning_framework_only"] = ""

    # ========================================================
    # DETAILED FTO ANALYSIS
    # ========================================================

    detailed_prompt = f"""

You are an experienced Patent Analyst.

You are performing the DETAILED FTO RELEVANCE ANALYSIS.

The common FTO methodology, claim rules, confidence rules, and
few-shot calibration examples are already provided in the system
message. Apply them exactly to learn the analysis.

DETAILED FTO ANALYSISs

1. Perform the detailed FTO claim analysis.
2. Identify the strongest/core actual relevant claims.
3. Identify their mandatory technical limitations.
4. Compare those limitations against the product evidence.
5. The final detailed rating must be stored in the existing
   `relevance` field.

IMPORTANT:

Routine or obvious implementation details must not be assumed to exist
in the product without supporting evidence.

============================================================
DETAILED RATING CALIBRATION
============================================================

For the final detailed rating, assign exactly one:

H
M+
L
NR

------------------------------------------------------------
H — HIGHLY RELEVANT
------------------------------------------------------------

Assign H when at least one actual patent claim is directed to the same
or substantially aligned core technical functionality as the product,
and there is no clearly established core material limitation of at least one patent claim that the product lacks, or is technically incompatible with.

H can still be appropriate(if it satisfies the actual core technical functions) when some claim details are:
- not explicitly disclosed;
- uncertain;
- described using different terminology;
- implementation-specific;
- contextual;
- routine technical details;


Do not require the product description to reproduce every minor/ routine claim detail
before assigning H.

However, do not assign H when the product evidence clearly establishes
that a core material limitation required by the relevant claim is absent or
technically incompatible.

------------------------------------------------------------
M+ — RELEVANT
------------------------------------------------------------

Assign M+ when there is substantial core technical correspondence between the product and at least one actual patent claim, but the correspondence does not meet the requirements for H under the common FTO rating rules.

This may occur when:

The product and the claimed invention share a meaningful technical architecture, combination of features, or core technical mechanism, but a material claim limitation is affirmatively shown to be absent or technically different.

The core technical functionality and claimed combination substantially correspond, but an important material claim limitation remains NOT DISCLOSED / UNCERTAIN and prevents a sufficiently supported H rating.

A missing material limitation does not automatically justify M+. Consider whether the remaining technical correspondence is substantial enough to support M+ rather than L or NR.

Do NOT assign M+ merely because a limitation is not mentioned.

M+ should require meaningful correspondence with the product's technical architecture or a meaningful combination of its technical features, not just an individual generic component.

------------------------------------------------------------
L — LESS RELEVANT
------------------------------------------------------------

Assign L when the patent's claims have some identifiable technical relationship, but it is weak, limited, or materially distinguished from the claimed technical solution.

L is appropriate when:
- the claimed technical concept or underlying mechanism is fundamentally different from the product's technical implementation;
- important material claim limitations clearly distinguish the claimed
  invention from the product;
- the strongest correspondence is only generic or peripheral components, features, or functionality; 
- The overlap exists primarily at the level of technical field, intended purpose, or general functionality, without meaningful correspondence in the underlying technical implementation.
- The product does not meaningfully correspond to the core technical combination required by even one patent claim
  
A limitation should support an L rating only when it is technically
meaningful and materially distinguishes the claimed solution from the product.

Do not assign L solely because one or more product details are
undisclosed or uncertain or routine.

-------------------------------------------------------------
NR - Non Relevant
-------------------------------------------------------------

Assign NR when the patent's claims have no meaningful technical relationship with the strongest claims and the product's core technical functionality. 

NR is appropriate when:

The strongest independent claims are directed to technical concepts or mechanisms that have no meaningful correspondence with the product's core technical functionality.
Any apparent overlap is limited to incidental terminology, generic components, or unrelated peripheral features.
The patent and product may belong to the same technical field or serve a similar general purpose, but their claimed and implemented technical solutions are substantially unrelated.

============================================================
INPUTS
============================================================

PRODUCT DESCRIPTION:
{state["product_description"]}

PRIMARY PRODUCT FEATURES:
{state["primary_product_features"]}

SECONDARY PRODUCT FEATURES:
{state["secondary_product_features"]}

============================================================
PATENT
============================================================

Publication Number:
{state["publication_number"]}

Title:
{state["title"]}

Abstract:
{state["abstract"]}

INDEPENDENT CLAIMS:
{state["independent_claims"]}

ALL CLAIMS:
{state["all_claims"]}

PRIMARY PATENT FEATURES:
{state["primary_patent_features"]}

SECONDARY PATENT FEATURES:
{state["secondary_patent_features"]}

============================================================
ANALYSIS TASK
============================================================

Identify the strongest 1–3 actual patent claims relevant to the product.

Analyze those claims according to the shared FTO methodology.

For the strongest relevant claims, identify the important core technical
limitations and compare them against the product.

Return comparisons only for important limitations of the strongest
relevant claims.

Each comparison must contain:

- product_feature
- patent_feature
- match_type
- reasoning

MATCH TYPES:

Exact Match:
The product explicitly supports the patent limitation.

Equivalent Match:
The product uses a technically equivalent mechanism, function, and
result despite different terminology or implementation.

Partial Match:
Meaningful technical correspondence exists, but the particular
limitation is not fully established.

No Match:
The available product evidence affirmatively indicates that the
limitation is absent, incompatible, or materially different.

Do not use No Match merely because the product description is silent.


The rationale must explain the FINAL detailed rating not merely repeat the Framework-Only rationale.

============================================================
OUTPUT
============================================================

Return:

1. comparisons
2. relevance
3. rationale
4. confidence
5. reasoning

The rationale must contain exactly 2–3 sentences.

Return ONLY valid JSON.

{detailed_parser.get_format_instructions()}
"""
    # ========================================================
    # CALL 2 — DETAILED ANALYSIS / VALIDATION
    # ========================================================

    try:

        start = time.time()

        detailed_response = llm.invoke(
            [
                SystemMessage(content=common_fto_system_prompt),
                HumanMessage(content=detailed_prompt),
            ],
            prompt_cache_key="relevanceiq-fto-common-v1",
            prompt_cache_retention="24h",
        )

        print(
            "Detailed analysis duration:",
            time.time() - start
        )

        try:
            cache_read = (
                detailed_response.usage_metadata
                .get("input_token_details", {})
                .get("cache_read", 0)
            )
            print(
                "Detailed analysis cached input tokens:",
                cache_read
            )
        except Exception:
            pass

        detailed_result = detailed_parser.parse(
            detailed_response.content
        )

        state["comparison"] = detailed_result.comparisons
        state["relevance"] = detailed_result.relevance
        state["rationale"] = detailed_result.rationale
        state["confidence"] = detailed_result.confidence
        state["reasoning"] = detailed_result.reasoning

    except Exception as e:

        print("=" * 80)
        print("DETAILED ANALYSIS PARSING ERROR")
        print(e)

        try:
            print(detailed_response.content)
        except Exception:
            pass

        state["comparison"] = []
        state["relevance"] = "error"
        state["rationale"] = "error"
        state["confidence"] = 0
        state["reasoning"] = ""

    return state
