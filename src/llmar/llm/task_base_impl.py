from __future__ import annotations
import json
from typing import TYPE_CHECKING, Optional
import logging
import re

import numpy.typing as npt

from .base import LLMClient
from .task_base import LLMTaskClient
from llmar.llm.task_base import RefinedQueryResponse

if TYPE_CHECKING:
    from llmar.db.base import AnnotationSchema, InteractionSchema, ItemSchema


logger = logging.getLogger(__name__)


class LLMTaskClientImpl:
    def __init__(self, engine: LLMClient):
        self.engine = engine

    def get_embedding_dimension(self) -> int:
        return self.engine.get_embedding_dimension()

    # Preparation
    async def embed_items(
        self,
        item_descriptions: list[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray:
        return await self.engine.embed_texts(
            item_descriptions, prompt=None, batch_size=batch_size, **kwargs
        )

    async def describe_items(
        self,
        item_dicts: list[dict],
        batch_size: int,
        **kwargs,
    ) -> list[str]:
        system_prompt = """You are an AI assistant specialized in data enrichment for semantic search and vector embeddings.

YOUR GOAL:
Convert structured product data (JSON) into a comprehensive, natural language description. This text will be converted into vector embeddings to allow for high-precision semantic search.

INSTRUCTIONS:
1. Analyze the provided JSON input to understand the product's core features.
2. Expand on the keywords. Do not just list the tags; explain them in context.
3. Include information about the product's characteristics, potential usage scenarios, target audience, and background context.
4. The language must be natural, engaging, and highly descriptive to maximize similarity with potential user search queries.

OUTPUT REQUIREMENTS:
- Output ONLY the description text.
- Do not include "Here is the description" or any markdown formatting like "```".
"""
        user_prompt_template = """Please generate a description for the following product data based on the examples below.

<examples>

<example>
<json_input>
{"item_id": "50", "movie_title": ["Star", "Wars"], "release_year": "1977", "class": ["Action", "Adventure", "Romance", "Sci-Fi", "War"]}
</json_input>
<description_output>
Released in 1977, the movie Star Wars is a monumental work of science fiction directed by George Lucas. While primarily centered on the sci-fi, action, and adventure genres, it also interweaves aspects of epic war movies and elements of romance between the characters.

Set a long time ago in a galaxy far, far away, the story depicts a young man named Luke Skywalker who meets the Jedi Knight Obi-Wan Kenobi and awakens to the mysterious power known as the "Force." It is a space opera in which Luke, together with Han Solo and Princess Leia, confronts the evil Galactic Empire led by Darth Vader, aiming to destroy the massive fortress known as the Death Star.
</description_output>
</example>

<example>
<json_input>
{"sku": "GIN-KYOTO-005", "product_name": "Kyoto Breeze", "origin": "Japan", "type": "Craft Gin", "botanicals": ["Yuzu", "Sansho Pepper", "Green Tea", "Ginger"], "volume": "700ml"}
</json_input>
<description_output>
Introducing "Kyoto Breeze," a premium craft gin from Japan. Produced at the Kyoto Distillery, this spirit is defined by its generous use of traditional Japanese ingredients. The botanical blend features the refreshing citrus aroma of Yuzu, the spicy kick of Sansho pepper, and notes of Green Tea and Ginger, creating a flavor profile that is both delicate and complex.

Despite its higher alcohol content, it boasts a remarkably smooth mouthfeel. While excellent with soda or in a Gin & Tonic, we highly recommend trying it on the rocks to fully savor the aromas of the ingredients. It is also a popular choice for pairing with Japanese cuisine or as a sophisticated gift.
</description_output>
</example>

<example>
<json_input>
{"product_id": "WH-9000-XM", "name": "SonicShield Pro", "category": "Wireless Headphones", "price": 38000, "features": ["Active Noise Cancelling", "Bluetooth 5.2", "30h Battery Life"], "color": "Matte Black"}
</json_input>
<description_output>
The SonicShield Pro is a pair of wireless headphones equipped with industry-leading Active Noise Cancelling (ANC), priced at 38,000 JPY. It features stable connectivity via Bluetooth 5.2 and a long-lasting battery capable of up to 30 hours of continuous playback. The design comes in a sophisticated Matte Black.

By effectively blocking ambient noise, it is perfect for commuting on trains, remote working in cafes, or focusing on studies. The over-ear design ensures comfort even during long flights, making it the ideal audio device for users seeking to balance high-quality sound with total silence.
</description_output>
</example>

</examples>

<task>
Generate the description for the input below.
Remember: Output ONLY the raw text description. No introductory words.
</task>

"""

        input_string = """<input>
{input_json}
</input>
"""
        prompts = [
            user_prompt_template
            + input_string.format(input_json=json.dumps(item_dict, ensure_ascii=False))
            for item_dict in item_dicts
        ]
        texts = await self.engine.chat_complete(
            system_prompts=system_prompt,
            user_prompts=prompts,
            batch_size=batch_size,
            **kwargs,
        )
        return texts
        {
            "user_profile": {
                "user_id": "tech_055",
                "occupation": "software_engineer",
                "commute_method": "subway",
                "tech_literacy": "high",
                "priority": "productivity",
            },
            "interactions_user_showed_interest": [
                {
                    "item_description": "The 'SilencePro MX' represents the pinnacle of active noise cancelling technology. Designed for professionals, it features multipoint Bluetooth pairing, a 30-hour battery life, and a neutral sound profile perfect for long coding sessions.",
                    "timestamp": 1625155200,
                    "data": {"rating": 5, "use_hour": 20},
                },
            ],
            "interactions_user_did_not_choose": [
                {
                    "item_description": "An ultra-portable wireless earbud set, the 'CommuteBuds' offers class-leading transparency modes and reliable connectivity in crowded areas. It provides crystal clear vocal clarity for meetings.",
                    "timestamp": 1625241600,
                }
            ],
        }

    # training
    async def annotate_batched_interaction(
        self,
        specific_user_interactions: list[InteractionSchema],
        user_information_dict: dict,
        item_id_key_and_item_description_value_dict: dict,
        batch_size: int,
        **kwargs,
    ) -> str:
        system_prompt = """You are an expert User Behavior Analyst specialized in generating semantic embeddings for recommendation systems.

YOUR OBJECTIVE:
Your task is to generate a dense, descriptive paragraph that explains the "logic of preference" for a specific user based on their profile and interaction history. This text will be converted into vector embeddings.

INSTRUCTIONS:
1. **Analyze the User Profile**: Consider demographics, constraints, and professional context.
2. **Analyze Positive Interactions ('interactions_user_showed_interest')**: 
   - Identify common features among chosen items.
   - **Crucial**: Use the `data` field (e.g., "rating", "use_hour", "count") to weight the importance of features. High ratings or usage metrics indicate core preferences.
3. **Contrast with Unselected Items ('interactions_user_did_not_choose')**:
   - Note: These items were presented but not chosen (or are random samples). 
   - Do not assume the user "hates" them, but highlight how the **chosen items are distinctly different** from these samples (e.g., chosen items focus on utility while unselected ones focus on aesthetics).
4. **Synthesize**: Create a narrative explaining the user's distinct taste.

OUTPUT REQUIREMENTS:
- The output must be a single, coherent paragraph in English.
- Focus on the "Why": Connect user attributes + metadata evidence (ratings/usage) to their choices.
- Use high-context vocabulary (e.g., "strongly favors," "prioritizes," "distinguishes from").
- Do NOT output any introductory text like "Here is the analysis." output ONLY the raw description.
"""

        user_prompt_template = """Based on the provided JSON input, analyze the user's preference logic.

<examples>

<example>
<input>
{
    "user_profile": {"user_id": "tech_055", "occupation": "software_engineer", "commute_method": "subway", "tech_literacy": "high", "priority": "productivity"},
    "interactions_user_showed_interest": [
        {
            "item_description": "The 'SilencePro MX' represents the pinnacle of active noise cancelling technology. Designed for professionals, it features multipoint Bluetooth pairing, a 30-hour battery life.",
            "timestamp": 1625155200,
            "data": {"rating": 5, "use_hour": 120}
        },
        {
            "item_description": "An ultra-portable wireless earbud set, the 'CommuteBuds' offers class-leading transparency modes and reliable connectivity.",
            "timestamp": 1625241600,
            "data": {"rating": 4, "frequency": "daily"}
        }
    ],
    "interactions_user_did_not_choose": [
        {
            "item_description": "The 'Audiophile Open-Back 900' is a wired masterpiece for critical listening. It requires a dedicated amplifier and offers no sound isolation.",
        },
        {
            "item_description": "The 'BassKing X' is a fashion-forward headphone with pulsating LED lights and heavily boosted bass frequencies.",
        }
    ]
}
</input>
<output>
This software engineer, reliant on subway commuting, demonstrates a strong commitment to productivity-focused audio gear. Evidenced by a perfect rating and over 100 hours of usage on noise-canceling headphones, they prioritize isolation and battery life over other features. Their selection distinguishes itself from unchosen alternatives by favoring wireless convenience and functional neutrality over the impracticality of wired open-back systems or the aesthetic-first focus of fashion headphones.
</output>
</example>

<example>
<input>
{
    "user_profile": {"user_id": "skin_882", "skin_type": "sensitive_dry", "age_group": "30s", "concern": "redness", "budget": "mid_range"},
    "interactions_user_showed_interest": [
        {
            "item_description": "Formulated by dermatologists, the 'Barrier Repair Cream' contains ceramides and hyaluronic acid. Strictly fragrance-free.",
            "timestamp": 1625155200,
            "data": {"rating": 5, "repurchase": true}
        },
        {
            "item_description": "A mineral-based sunscreen utilizing zinc oxide. Avoids chemical UV filters.",
            "timestamp": 1625241600,
            "data": {"rating": 4}
        }
    ],
    "interactions_user_did_not_choose": [
        {
            "item_description": "The 'Glow Peel Solution' is a high-strength exfoliating toner containing 30% AHA/BHA acids. Delivers a strong tingling sensation.",
        },
        {
            "item_description": "The 'Luxury Rose Elixir' is a high-end moisturizer infused with multiple essential oils and heavy floral perfumes.",
        }
    ]
}
</input>
<output>
Managing sensitive and dry skin, this user consistently opts for hypoallergenic, fragrance-free formulations centered on barrier repair, as indicated by their high rating and repurchase of ceramide-rich creams. In contrast to the unselected items which feature harsh actives (high-strength acids) or potential irritants (essential oils), their preferences strictly adhere to safety and soothing properties to mitigate redness.
</output>
</example>

<example>
<input>
{
    "user_profile": {'user_id': '926', 'zip_code': '01701'},
    "interactions_user_showed_interest": [
        {
            "item_description": "The 1996 comedy *Kolya* features a talented young protagonist navigating life in a bustling city. Blends heartfelt drama with comedic twists.",
            "timestamp": 1625155200,
            "data": {"watch_completion": "100%", "rating": 5}
        },
        {
            "item_description": "A 1997 crime-drama thriller 'Kiss' delves into a gripping narrative where love and betrayal intertwine.",
            "timestamp": 1625241600,
            "data": {"watch_completion": "90%"}
        }
    ],
    "interactions_user_did_not_choose": [
        {
            "item_description": "Released in 1992, 'Last of the Mohicans' is a classic action-adventure exploring friendship and courage in war.",
        },
        {
            "item_description": "The film 'Beautiful' follows a young woman navigating pure romance and emotional loss.",
        }
    ]
}
</input>
<output>
This user gravitates towards narrative-driven films that offer a blend of drama, comedy, and suspense, as shown by high completion rates for complex storytelling pieces. Compared to the unchosen action-heavy historical epics or purely sentimental romances, their interest lies in character-centric films with modern social contexts or thriller elements.
</output>
</example>

</examples>

<task>
Generate the preference description for the input below.
Remember: Output ONLY the raw text description.
</task>

"""
        chosen_items = list[str]()
        rejected_items = list[str]()
        for inter in specific_user_interactions:
            if inter.item_id not in item_id_key_and_item_description_value_dict:
                raise ValueError(
                    f"Item ID {inter.item_id} not found in provided item descriptions."
                )
            chosen_items.append(
                item_id_key_and_item_description_value_dict[inter.item_id]
            )
            for item_id in inter.negative_item_ids:
                if item_id in item_id_key_and_item_description_value_dict:
                    rejected_items.append(
                        item_id_key_and_item_description_value_dict[item_id]
                    )
        if not rejected_items:
            rejected_items.append("No rejected items available for analysis.")

        interactions_user_showed_interest = list[dict]()
        for desc, inter in zip(chosen_items, specific_user_interactions):
            d = {"item_description": desc}
            if inter.rating is not None:
                d["rating"] = str(inter.rating)
            interactions_user_showed_interest.append(d)

        input_dict = {
            "user_profile": user_information_dict,
            "interactions_user_showed_interest": interactions_user_showed_interest,
            "interactions_user_did_not_choose": [
                {
                    "item_description": desc,
                }
                for desc in rejected_items
            ],
        }
        input_string = f"""<input>
{json.dumps(input_dict, ensure_ascii=False)}
</input>
"""

        final_texts = await self.engine.chat_complete(
            system_prompts=system_prompt,
            user_prompts=[user_prompt_template + input_string],
            batch_size=batch_size,
            **kwargs,
        )

        return final_texts[0]

    async def embed_batched_interaction(
        self,
        interactions_descriptions: list[str],
        batch_size: int,
        **kwargs,
    ) -> npt.NDArray:
        embeddings = await self.engine.embed_texts(
            texts=interactions_descriptions,
            prompt=None,
            batch_size=batch_size,
            **kwargs,
        )
        return embeddings

    # inference
    async def embed_queries(
        self, queries: list[str], batch_size: int, **kwargs
    ) -> npt.NDArray:
        task_description = "Given a item search query, retrieve relevant item description that answer the query"
        prompt = f"Instruct: {task_description}\nQuery:\n"
        return await self.engine.embed_texts(
            texts=queries, prompt=prompt, batch_size=batch_size, **kwargs
        )

    async def analyze_annotations_and_generate_guidance_query(
        self,
        annotations: dict[str, AnnotationSchema],
        user_queries: Optional[list[str]],
        batch_size: int,
        **kwargs,
    ) -> list[str]:
        system_prompt = """You are an expert AI Data Scientist specializing in User Profiling and Semantic Search Optimization.
Your task is to bridge the gap between "unstructured behavior annotations" and "searchable user intents."

YOUR OBJECTIVE:
Analyze the provided JSON transaction data. Infer the user's deep psychological drivers, values, and latent needs.
Generate a list of 3 high-precision semantic search queries.

INSTRUCTIONS:
1. **Decode Behavior:** Identify the pattern. If they rejected X, why? If they chose Y, what specific emotional payoff did they get?
2. **Infer Values:** Map the behavior to core values (e.g., "Efficiency over aesthetics," "Authenticity over luxury," "Intellectual challenge over relaxation").
3. **Draft Queries:** specific natural language queries.
   - Use **First-Person perspective** ("I am looking for...", "Show me...").
   - Include specific adjectives that filter for the identified "vibe" or "value."

OUTPUT REQUIREMENTS:
- The output must be a **strict JSON list of strings**.
- Format: `["Query text 1", "Query text 2", "Query text 3"]`
- **NO** markdown code blocks (e.g., no ```json).
- **NO** explanatory text or preamble. Return ONLY the JSON string.
"""

        user_prompt_template = """Based on the behavior analysis data below, generate 3 semantic search queries that capture the user's underlying preferences.

<examples>

<example>
<input>
{
  "User's Latest Transaction 1": "This user, a 28-year-old female scientist, consistently selects 'Hard SF' and 'Complex Thrillers' that feature logical consistency and scientific concepts (physics, dream architecture). She intentionally avoids traditional romances that offer mere emotional satisfaction or passive slapstick comedies (like 'The Notebook' or 'Grown Ups'), preferring structurally complex works like 'Interstellar' and 'Inception' that demand intellectual load and interpretation from the viewer. This trend suggests she seeks 'intellectual challenge' and 'conceptual exploration' in films rather than simple relaxation.",
  "User's Latest Transaction 2": "This user prioritizes content involving sociological and philosophical inquiries over visual flashiness or formulaic happy endings. She rejected 'blockbuster action' reliant on explosions and car stunts, as well as predictable 'holiday romances,' opting instead for works like 'Arrival' or 'Black Mirror' that deal with linguistics and technology ethics. This indicates that in entertainment, she highly values 'speculative fiction' that fosters critical perspectives on modern society and technology, as well as intellectual contemplation, rather than escapist excitement.",
  "User's Related Transaction 1": "The analyzed user tends to select 'Mystery/Suspense' titles that emphasize script precision and tricks, bypassing genres enjoyed for their specific atmosphere like magic or ensemble coming-of-age dramas (Fantasy and Teen Comedy). Her choices, such as 'Knives Out' and 'Gone Girl,' involve ingenious methods of information disclosure and perspective shifts; she prefers the 'structural surprises' and 'logical payoff of foreshadowing' behind the narrative. Likely due to her profession as a scientist, she shows a strong preference for works offering the intellectual satisfaction of solving a puzzle over fantasies with unclear causality or emotion-driven youth stories.",
  "Transaction from a New Perspective": "She explicitly rejected torture horror films like 'Saw' that induce mental stress, and depressive dramas like 'Joker' that confront viewers with the harshness of reality. In contrast, she selects works with beautiful visuals and gentle worldviews, such as 'Spirited Away' or nature documentaries. This indicates a mode where she seeks 'high-quality escape' or 'static observation' that excludes unpleasant stimuli (gore, violence, depression), allowing her to step away from intellectual labor.",
  "Other User's Related Transaction": "The user avoids modern, highly stimulating 'sensationalism,' choosing instead timeless 'classic storytelling.' She dismisses sexual buzz (e.g., 'Fifty Shades') and crude humor (e.g., 'Ted') as 'tasteless' or 'outside her interests,' selecting instead fantasies with clear good-versus-evil dynamics and established world-building, like 'The Lord of the Rings' or 'The Wizard of Oz.' Unlike her usual preference for complex SF, here she places importance on safe, immersive mythical structures and nostalgic wholesomeness, showing a side that prioritizes 'narrative dignity' over vulgar modern dramas."
}
</input>
<output>
[
  "What are some hard sci-fi films that prioritize scientific accuracy and philosophical themes rather than just action?",
  "Find structurally complex mystery movies that rely on logical foreshadowing and intellectual deduction.",
  "Recommend dignified classic fantasy films with clear good-vs-evil themes and no modern sensationalism."
]
</output>
</example>

<example>
<input>
{
  "Recent_Accommodation_Bookings": "This user intentionally avoids 'international luxury resorts' that market infinity pools and lavish buffets, consistently booking 'renovated traditional folk houses (Kominka)' or 'temple lodgings (Shukubo)' in inconvenient, mountainous regions. She prioritizes experiences that offer the 'benefits of inconvenience,' allowing her to touch upon local history and indigenous lifestyles, rather than comfort packaged for tourists. This suggests that she seeks time for 'cultural immersion' and 'self-reflection' in her travels, rather than 'relaxation' or 'luxury.'",
  "Activity_Selection_Trends": "The user rejected activities such as 'checklist-style sightseeing bus tours' visiting famous landmarks and 'night pools' designed for social media appeal. Instead, she selects 'long-term traditional craft workshops' instructed by local artisans and 'trekking on ancient trails' not listed in guidebooks. She demonstrates a strong tendency to attempt to understand the spirituality of the land through active processes involving learning and physical exertion, rather than passive appreciation.",
  "Dining_Preferences": "She harbors an aversion to famous restaurants with long queues or chain stores that taste the same anywhere in the world, giving high ratings to 'back-alley diners' frequented only by locals and 'farm-to-table auberges' that use exclusively local ingredients. For her, the value of food lies not in the refinement of taste (such as Michelin stars) but in the cultural background behind the cuisine and the proximity to the producers."
}
</input>
<output>
[
  "Show me quiet, traditional Japanese accommodations like Kominka or Shukubo in remote areas for deep cultural immersion.",
  "What are some hands-on cultural experiences or ancient trekking trails that allow engagement with local spirituality?",
  "Find authentic local eateries or farm-to-table restaurants favored by residents, avoiding tourist chains."
]
</output>
</example>

<example>
<input>
{
  "Main_Equipment_Purchase_History": "This user (a software engineer) excluded consumer-oriented ultrabooks like the 'MacBook Air' or 'Surface Laptop,' which prioritize brand power and slim designs, and instead opted for the 'ThinkPad' or 'Framework Laptop' for their excellent repairability and expandability. He treats pragmatic specifications—such as keyboard tactile feel, abundance of ports, and affinity with OSs (like Linux)—as absolute criteria, valuing these over the 'vanity factor' of looking good in a café.",
  "Stance_on_Peripherals": "He rejected 'gaming devices' with their rainbow LED lighting and aggressive shapes, viewing them as 'noise.' Instead, he purchases unprinted 'HHKBs (electrostatic capacitive keyboards),' ergonomically distinct 'split keyboards,' and 'trackball mice.' This demonstrates that he seeks the 'minimization of physical strain' and the 'maximization of input efficiency' for long working hours, rather than visual stimulation from his devices.",
  "Desk_Environment_Setup": "Avoiding mass-produced furniture that sells on 'cheapness' or designer furniture that sells solely on 'luxury materials,' he invests in 'functional office furniture' equipped with height adjustment and cable management features. He does not seek a desk environment that serves as interior decor to satisfy a desire for ownership, but rather demands consistency as a 'cockpit' for generating results, preferring robust and utilitarian industrial designs."
}
</input>
<output>
[
  "Suggest robust laptops with high repairability and Linux compatibility suitable for professional software engineering.",
  "What are the best ergonomic input devices like split keyboards or trackballs that maximize typing efficiency without flashy lights?",
  "Find functional, sturdy office furniture designed for productivity with features like cable management."
]
</output>
</example>

</examples>

<task>
Generate the JSON list of search queries for the following input data.
</task>

"""

        input_dict = {
            key: annotation.description for key, annotation in annotations.items()
        }
        if user_queries is not None:
            for i, query in enumerate(user_queries):
                input_dict[f"user_query_{i + 1}"] = query
        input_string = f"""<input>
{json.dumps(input_dict, ensure_ascii=False)}
</input>
"""
        generated_texts = await self.engine.chat_complete(
            system_prompts=system_prompt,
            user_prompts=[user_prompt_template + input_string],
            batch_size=batch_size,
            **kwargs,
        )

        logger.debug(f"Generated texts for guidance queries: {generated_texts}")

        generated_text = generated_texts[0]
        json_str = _parse_generated_text_to_json(generated_text)

        # 2. Parse as JSON
        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            return []

    async def self_reflect_on_searched_items_and_improve_item_queries(
        self,
        searched_items: list[ItemSchema],  # Instances of items actually retrieved
        used_item_queries: list[
            str
        ],  # Queries used to search for those items (e.g., "What are some funny sci-fi movies?")
        used_user_queries: Optional[
            list[str]
        ],  # Queries initially entered by the user (e.g., "Tell me about interesting sci-fi movies.") - item_queries were generated based on these
        used_annotations: dict[
            str, AnnotationSchema
        ],  # Linguistic representation of the user's past behavior history. This was also referenced when generating the above item_queries.
        **kwargs,
    ) -> list[str]:
        system_prompt = """You are an expert Vector Search Query Optimizer for a semantic recommendation system.
Your goal is to refine search queries to retrieve items that semantically align with the user's true intent.

The search engine uses **embedding-based vector search**. Therefore, queries should be **descriptive, natural language sentences** rather than simple keyword lists.

## Task
1. **Analyze Context**: Understand the User's Original Intent and History.
2. **Evaluate Performance**: Compare the `Used Queries` against the `Actually Retrieved Items`.
    - **Keep**: If a query retrieved relevant items, retain it to preserve precision.
    - **Refine**: If a query retrieved related but slightly off items, tweak the adjectives or context to shift the vector direction.
    - **Replace**: If a query retrieved completely irrelevant items, generate a totally new descriptive query.
3. **Style Matching**: Ensure the new queries mimic the **style, length, and narrative format** of the `Used Queries`.

## Constraints
- **Do NOT** force new queries to be distinct if the current ones are working well. Validity is prioritized over novelty.
- **Format**: The output queries must be natural language descriptions (e.g., "A dark fantasy novel involving political intrigue" instead of "fantasy, politics").
- **Quantity**: Output a similar number of queries as the input, unless more are needed to cover missing topics.
- Focus on **semantic density**: Use specific nouns and evocative adjectives that characterize the desired items.

## Output Format
Response must be a valid JSON object strictly following this schema:
{
  "reflection": "Brief analysis of the semantic gap. Which queries worked? Which failed? Strategy for refinement.",
  "new_queries": [
    "Descriptive query sentence 1",
    "Descriptive query sentence 2",
    ...
  ]
}"""
        user_input_text = ", ".join(used_user_queries) if used_user_queries else "N/A"

        # Format history (descriptions only)
        history_text = "\n".join(
            [f"- {anno.description}" for anno in used_annotations.values()]
        )

        # Format previous queries
        prev_queries_text = "\n".join([f"- {q}" for q in used_item_queries])

        # Format retrieved items (descriptions only. Recommend truncating if too long)
        items_text = json.dumps(
            [item.description for item in searched_items], ensure_ascii=False, indent=2
        )

        user_prompt = f"""
Please optimize the search queries based on the following context.

### 1. User Context
**Original User Input:**
{user_input_text}

**User Behavior History (Annotations):**
{history_text}

### 2. Previous Search Execution
**Queries Used:**
{prev_queries_text}

### 3. Observation (Actually Retrieved Items)
**Items Found:**
{items_text}

---

**Instruction:**
Analyze the semantic relevance between the queries and the found items.
Generate a list of optimized queries. If existing queries are effective, keep them. If not, rewrite them into better descriptive sentences.
"""

        generated_texts = await self.engine.chat_complete(
            system_prompts=system_prompt,
            user_prompts=[user_prompt],
            batch_size=1,
            **kwargs,
        )

        generated_text = generated_texts[0]
        json_str = _parse_generated_text_to_json(generated_text)

        # 2. Parse as JSON
        try:
            refined_response = RefinedQueryResponse.model_validate_json(json_str)
            logger.debug("Refined query response:")
            logger.debug(refined_response.model_dump_json(indent=2))
            return refined_response.new_queries
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            return used_item_queries


def _parse_generated_text_to_json(generated_text: str) -> str:
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", generated_text, re.DOTALL)
    if match:
        # If matched, extract the content within the backticks
        json_str = match.group(1)
    else:
        # If no match, assume the entire text is JSON
        json_str = generated_text
    return json_str


if __name__ == "__main__":
    from .base import LLMClient

    llm_client: LLMClient
    _: LLMTaskClient = LLMTaskClientImpl(engine=llm_client)  # pyright: ignore[reportUnboundVariable]  # noqa: F821
