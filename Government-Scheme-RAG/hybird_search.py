from vectorstore import vectordb
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from chunks import chunks


# ============================================================
# 1. Detect scheme from user query
# ============================================================

def detect_scheme(query, chunks):

    # Get actual scheme names from metadata
    schemes = {
        doc.metadata.get("scheme")
        for doc in chunks
        if doc.metadata.get("scheme")
    }

    query_lower = query.lower().strip()


    # --------------------------------------------------------
    # Direct matching
    # Example:
    # "What is Startup India?"
    # --------------------------------------------------------

    for scheme in schemes:

        if scheme.lower() in query_lower:
            return scheme


    # --------------------------------------------------------
    # Alias matching
    # Map user terminology -> actual metadata name
    # --------------------------------------------------------

    aliases = {

        "PM Fasal Bima Yojana (PMFBY)": [
            "pmfby",
            "pm fasal bima yojana",
            "fasal bima",
            "crop insurance"
        ],

        "PM-KISAN SCHEME": [
            "pm-kisan",
            "pm kisan",
            "pmkisan",
            "kisan samman nidhi"
        ],

        "PM Awas Yojana (Urban & Rural)": [
            "pm awas yojana",
            "pmay",
            "pmay urban",
            "pmay rural",
            "awas yojana"
        ],

        "Startup India": [
            "startup india"
        ]
    }


    # --------------------------------------------------------
    # Check aliases
    # --------------------------------------------------------

    for scheme, scheme_aliases in aliases.items():

        # Only return a scheme if it actually exists
        # in the document metadata
        if scheme not in schemes:
            continue

        for alias in scheme_aliases:

            if alias.lower() in query_lower:
                return scheme


    return None


# ============================================================
# 2. Get chunks for selected scheme
# ============================================================

def get_scheme_chunks(chunks, scheme_name):

    return [
        doc
        for doc in chunks
        if doc.metadata.get("scheme") == scheme_name
    ]


# ============================================================
# 3. Create scheme-specific hybrid retriever
# ============================================================

def get_retriever(query):

    # --------------------------------------------------------
    # Detect scheme
    # --------------------------------------------------------

    scheme_name = detect_scheme(
        query,
        chunks
    )


    if scheme_name is None:

        # print("No scheme detected")

        return None


    # print("=" * 60)
    # print("Detected Scheme:", scheme_name)
    # print("=" * 60)


    # --------------------------------------------------------
    # Get scheme-specific chunks
    # --------------------------------------------------------

    scheme_chunks = get_scheme_chunks(
        chunks,
        scheme_name
    )


    # print("Scheme chunks:", len(scheme_chunks))


    if not scheme_chunks:

        # print("No chunks found for:", scheme_name)

        return None


    # ========================================================
    # BM25
    # ========================================================

    bm25_retriever = BM25Retriever.from_documents(
        scheme_chunks
    )

    bm25_retriever.k = 5


    # ========================================================
    # Vector
    # ========================================================

    vector_retriever = vectordb.as_retriever(

        search_type="similarity_score_threshold",

        search_kwargs={
            "score_threshold": 0.5,
            "k": 5,

            "filter": {
                "scheme": scheme_name
            }
        }
    )


    # ========================================================
    # Hybrid
    # ========================================================

    ensemble_retriever = EnsembleRetriever(

        retrievers=[
            bm25_retriever,
            vector_retriever
        ],

        weights=[
            0.4,
            0.6
        ],

        c=60
    )


    return ensemble_retriever