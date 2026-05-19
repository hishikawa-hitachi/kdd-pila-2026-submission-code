from typing import Optional
import logging

from llmar.llm.task_base import LLMTaskClient
from llmar.db.base import AnnotationSchema


logger = logging.getLogger(__name__)


async def test_analyze_annotation(
    llm_task_client: LLMTaskClient,
    queries: Optional[list[str]] = None,
    annotation_dict: Optional[dict[str, AnnotationSchema]] = None,
):
    # create dummy annotation_dict if not provided
    if annotation_dict is None:
        annotation_dict = dict[str, AnnotationSchema]()

        annotation_dict["user_recent_interaction1"] = AnnotationSchema(
            id="128_147_148_562_623",
            description="As a writer with a distinct appreciation for layered storytelling, this user gravitates toward films that merge intellectual depth with emotional resonance, consistently selecting narratives that balance genre conventions with complex thematic exploration. They favor productions that weave surreal or historical settings—such as post-apocalyptic Paris, Victorian scientific obsession, or Cold War naval intrigue—with intricate character arcs and moral ambiguity, whether through dark comedy, romantic tension, or visceral action. The absence of rejected items indicates an inclusive yet discerning taste that prioritizes cinematic artistry and narrative sophistication above all else.",
            timestamp=889751680.0,
            item_ids=[171, 20, 33, 265, 61],
            user_id=1,
            vector=[0.0] * llm_task_client.get_embedding_dimension(),
        )

        annotation_dict["user_recent_interaction2"] = AnnotationSchema(
            id="93_165_646",
            description='This user, a 49-year-old writer, demonstrates a clear preference for films that blend compelling narratives with emotional depth and cultural resonance, selecting titles such as "Dirty Dancing," which masterfully combines vibrant musical elements with a heartfelt romantic storyline, and "Glengarry Glen Ross," a gripping drama that explores moral dilemmas and the high-pressure world of real estate sales. Additionally, their choice of "The Rock" reveals an appreciation for intense action-thriller experiences that feature strategic heroics and explosive set pieces, indicating a diverse yet focused interest in stories that balance dramatic tension with memorable, adrenaline-fueled sequences.',
            timestamp=878542208.0,
            item_ids=[155, 160, 117],
            user_id=1,
            vector=[0.0] * llm_task_client.get_embedding_dimension(),
        )

    for k, v in annotation_dict.items():
        logger.debug(f"Annotation Key: {k}")
        logger.debug(
            f"Annotation Value: {v.model_dump_json(exclude={'vector'}, indent=2)}"
        )

    item_queries = (
        await llm_task_client.analyze_annotations_and_generate_guidance_query(
            annotations=annotation_dict,
            user_queries=queries,
            batch_size=1,
        )
    )

    for i, item_query in enumerate(item_queries):
        logger.debug(f"Generated Query {i + 1}: {item_query}")

    _new_item_queries = (
        await llm_task_client.self_reflect_on_searched_items_and_improve_item_queries(
            searched_items=[],
            used_item_queries=item_queries,
            used_user_queries=queries,
            used_annotations=annotation_dict,
        )
    )
