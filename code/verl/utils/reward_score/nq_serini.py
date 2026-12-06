import json
import logging
import random
import re

logger = logging.getLogger(__name__)

try:
    import utils.java_init  # noqa: F401  (imported for its side effect: sets JAVA_HOME)
except ImportError:
    logger.warning('Failed to import java_init', exc_info=True)

from pyserini.eval.evaluate_dpr_retrieval import SimpleTokenizer, has_answers
from pyserini.search.lucene import LuceneSearcher

from verl.utils.reward_score import query_terms

# Instead of initializing at import time, we'll create a global variable but initialize it later
_searcher = None
_tokenizer = SimpleTokenizer()

def get_searcher():
    """Lazily initialize and return the searcher instance."""
    global _searcher
    if _searcher is None:
        _searcher = LuceneSearcher.from_prebuilt_index('wikipedia-dpr-100w')
    return _searcher


def extract_solution(solution_str):
    """Extract the equation from the solution string."""
    # Remove everything before the first "Assistant:"
    if "Assistant:" in solution_str:
        processed_str = solution_str.split("Assistant:", 1)[1].strip()
    elif "<|im_start|>assistant" in solution_str:
        processed_str = solution_str.split("<|im_start|>assistant", 1)[1].strip()
    else:
        logger.debug('Failed to locate model response header')
        return None, ""

    # Regular expression to find the last occurrence of <answer>...</answer>
    answer_pattern = r'<answer>(.*?)</answer>'
    matches = re.findall(answer_pattern, processed_str, re.DOTALL)  # Use re.DOTALL to match multiline content

    if matches:
        return matches[-1].strip(), processed_str  # Return the last matched answer
    else:
        logger.debug('No valid answer tags found')
        return None, processed_str
        

def validate_response_structure(processed_str: str, do_print: bool) -> bool:
    """Performs comprehensive validation of response structure.
    
    Args:
        processed_str: Processed response string from the model
        
    Returns:
        Boolean indicating whether all formatting requirements are met
    """
    if do_print:
        logger.debug('[Structure Validation]')
    validation_passed = True

    # Check required tags
    tags = {
        'think_start': ('<think>', 1),
        'think_end': ('</think>', 1),
        'answer_start': ('<answer>', 1),
        'answer_end': ('</answer>', 1)
    }

    positions = {}
    for tag_name, (tag_str, expected_count) in tags.items():
        count = processed_str.count(tag_str)
        positions[tag_name] = pos = processed_str.find(tag_str)
        
        if do_print:
            logger.debug('%s: count=%s, position=%s', tag_str, count, pos)
        
        if count != expected_count:
            if do_print:
                logger.debug('%s appears %s times (expected %s)', tag_str, count, expected_count)
            validation_passed = False

    # Verify tag order
    if (positions['think_start'] > positions['think_end'] or
        positions['think_end'] > positions['answer_start'] or
        positions['answer_start'] > positions['answer_end']):
        if do_print:
            logger.debug('Incorrect tag order: Expected <think>...</think><answer>...</answer>')
        validation_passed = False
    else:
        if do_print:
            logger.debug('Tag sequence validation passed')
    
    return validation_passed


search_json_schema = {
    'title': 'search',
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            # "maxLength": 1000
        }
    },
    "required": ["query"]
}


def extract_json_from_llm_output(text):
    pattern = r"```json\n([\s\S]+?)\n```"
    matched_jsons = re.findall(pattern, text)
    
    if matched_jsons:
        extracted_json = matched_jsons[-1]  # get the final one
        return json.loads(extracted_json)
    else:
        # backup plan
        pattern = r"\{.*?\}"
        matched_jsons = re.findall(pattern, text, re.DOTALL)
        
        if matched_jsons:
            extracted_json = matched_jsons[-1]  # get the final one
            return json.loads(extracted_json)
        else:
            raise ValueError('No JSON structure found.')
        
        
def run_index_search_bm25(search_query, topk=50):
    
    searcher = get_searcher()
    assert searcher is not None, "pyserini could not load the prebuilt 'wikipedia-dpr-100w' index"
    
    # Rate limit checking
    hits = searcher.search(search_query, k=topk)
    
    # Parse lazily: the caller stops at the first hit that contains an answer.
    doc_list = (json.loads(hit.lucene_document.get('raw'))['contents'] for hit in hits)
    
    return doc_list
    
def calculate_answer_score_scale(answer_text, label, do_print=False, dedup_query_terms=False):
    """Calculate answer score based on answer span rank.

    With `dedup_query_terms`, each keyword of the query is searched once (see query_terms).
    """
    assert isinstance(label, list), f"label must be a list of answer strings, got {type(label).__name__}"
    if len(label) == 0:
        raise ValueError("nq_serini reward got an empty label (no answer strings)")
    analyze = query_terms.lucene_analyze() if dedup_query_terms else None
    # Malformed model output scores -4.
    try:
        pred_query = json.loads(answer_text)["query"]
    except (json.JSONDecodeError, KeyError, TypeError):
        logger.debug('Error in evaluation: malformed query')
        return -4

    # Executing the model's query must never crash training: any failure is logged and scored
    # -4, exactly as before. Misconfiguration was already rejected above.
    try:
        search_query = pred_query
        if analyze is not None:
            search_query = query_terms.dedup_query_terms(pred_query, analyze)
            logger.debug('Deduplicated query: %r -> %r', pred_query, search_query)
        doc_list = run_index_search_bm25(search_query, topk=3000)
    
        rank = 3001

        # Only need to check up to rank 100 since that's the last meaningful score threshold
        for i, doc in enumerate(doc_list):
            if has_answers(doc, label, _tokenizer, regex=False):
                rank = i + 1
                break
        
        if do_print:
            logger.debug('Rank: %s', rank)
    
        if rank <= 5:
            answer_score = 5
        elif rank <= 20:
            answer_score = 4
        elif rank <= 50:
            answer_score = 2
        elif rank <= 100:
            answer_score = 1
        elif rank <= 1000:
            answer_score = 0.5
        elif rank <= 3000:
            answer_score = 0.1
        else:
            answer_score = -3.5
    except Exception:
        logger.exception("Search/scoring failed for model query %r; scoring -4", str(pred_query)[:200])
        return -4

    return answer_score


def compute_score(solution_str, ground_truth, dedup_query_terms=False):
    """The scoring function for countdown task.

    Args:
        solution_str: the solution text
        ground_truth: dictionary containing target number and available numbers
        dedup_query_terms: search each keyword of the model's query once (reward_model.dedup_query_terms)
    """

    # label is a list of groundtruth pmids
    label = ground_truth['target'].tolist()
    
    answer_text, processed_str = extract_solution(solution_str)
    
    do_print = random.randint(1, 32) == 1

    # Validate response structure
    response_format_correct = validate_response_structure(processed_str, do_print)
    format_correct = response_format_correct

    format_score = 1 if format_correct else -4

    if do_print:
        logger.info('--------------------------------\nSolution string: %s\nTarget: %s |', solution_str, label)
    
    answer_score = 0
    if format_correct and answer_text:
        answer_score = calculate_answer_score_scale(answer_text, label, do_print, dedup_query_terms)

    total_score = format_score + answer_score

    if do_print:
        logger.info('\n%s\n%s\n  Format: %s\n  Answer: %s\n  Total: %s\n%s', "-" * 80, " Final Score ".center(80, '-'),
                    format_score, answer_score, total_score, "=" * 80)

    return total_score
    