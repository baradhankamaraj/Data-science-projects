import faiss
import numpy as np

from embeddings import embedds


# ---------------------------------------
# Get embedding dimension
# ---------------------------------------

dimension = len(
    embedds.embed_query("Hello")
)


# ---------------------------------------
# Create FAISS index
# ---------------------------------------

index = faiss.IndexFlatIP(dimension)


# ---------------------------------------
# Cache storage
# ---------------------------------------

questions = []
answers = []
intents = []


# ---------------------------------------
# Detect intent
# ---------------------------------------

def get_intent(question):

    question = question.lower().strip()


    # Objectives
    if any(word in question for word in [
        "objective",
        "objectives",
        "purpose",
        "purposes",
        "aim",
        "aims",
        "goal",
        "goals"
    ]):
        return "objectives"


    # Eligibility
    if any(word in question for word in [
        "eligible",
        "eligibility",
        "who can apply",
        "who can get",
        "who is eligible"
    ]):
        return "eligibility"


    # Benefits
    if any(word in question for word in [
        "benefit",
        "benefits",
        "advantage",
        "advantages"
    ]):
        return "benefits"


    # Premium
    if any(word in question for word in [
        "premium",
        "premiums",
        "cost",
        "payment"
    ]):
        return "premium"


    # Coverage
    if any(word in question for word in [
        "coverage",
        "covered",
        "risks covered",
        "risk"
    ]):
        return "coverage"


    # Claim
    if any(word in question for word in [
        "claim",
        "claims",
        "claim process"
    ]):
        return "claim"


    # Definition
    if any(word in question for word in [
        "what is",
        "what does",
        "meaning",
        "stands for",
        "full form"
    ]):
        return "definition"


    return "general"


# ---------------------------------------
# Create normalized embedding
# ---------------------------------------

def create_embedding(question):

    embedding = embedds.embed_query(question)

    embedding = np.array(
        [embedding],
        dtype=np.float32
    )

    # Normalize for cosine similarity
    faiss.normalize_L2(embedding)

    return embedding


# ---------------------------------------
# Add answer to cache
# ---------------------------------------

def add_to_cache(question, answer):

    embedding = create_embedding(question)

    index.add(embedding)

    questions.append(question)
    answers.append(answer)

    # Store intent
    intents.append(
        get_intent(question)
    )


# ---------------------------------------
# Search cache
# ---------------------------------------

def search_cache(question, threshold=0.95):

    if index.ntotal == 0:
        return None


    # Create normalized query embedding
    embedding = create_embedding(question)


    # Get query intent
    query_intent = get_intent(question)


    # Search top 5 instead of only top 1
    scores, ids = index.search(
        embedding,
        min(5, index.ntotal)
    )


    # Check candidates
    for score, idx in zip(
        scores[0],
        ids[0]
    ):

        if idx == -1:
            continue


        # Similarity check
        if score < threshold:
            continue


        cached_intent = intents[idx]


        # print(
        #     f"Similarity: {score:.3f}"
        # )

        # print(
        #     f"New question: {question}"
        # )

        # print(
        #     f"Cached question: {questions[idx]}"
        # )

        # print(
        #     f"New intent: {query_intent}"
        # )

        # print(
        #     f"Cached intent: {cached_intent}"
        # )


        # --------------------------------
        # Intent must also match
        # --------------------------------

        if query_intent == cached_intent:

            # print(
            #     f"Semantic Cache Hit: {score:.3f}"
            # )

            return answers[idx]


        # print(
        #     "Cache rejected: Different intent"
        # )


    return None 