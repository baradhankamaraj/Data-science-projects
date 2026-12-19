import json
import re
from llm import llm_call
from hybird_search import get_retriever







def is_scheme_question(question):

    messages = [
        {
            "role": "system",
            "content": """
            You are a strict classifier for an Indian Government Scheme
            question-answering system.

            Classify the user's question as:

            YES = The question asks about an Indian Government Scheme,
            government welfare scheme, government program, subsidy,
            scheme benefit, eligibility, objective, application process,
            financial assistance, coverage, implementation, or features
            of a government scheme.

            NO = The question is unrelated to Indian Government Schemes.

            Examples of YES:
            - What is PM-KISAN?
            - What are the objectives of PMFBY?
            - Who is eligible for PM-KISAN?
            - What benefits does PMFBY provide?
            - How can I apply for PM-KISAN?
            - What is the subsidy under this scheme?

            Examples of NO:
            - Who is the Prime Minister of India?
            - Who is the President of India?
            - What is the capital of India?
            - What is the history of India?
            - What is the population of India?
            - Who is the current Finance Minister?

            Return ONLY:
            YES
            or
            NO
            """
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = llm_call(
        messages,
        temperature=0,
        max_tokens=150,
        reasoning_effort="low"
    )

    # print("RAW LLM RESPONSE:", repr(response))

    result = response.strip().upper()

    # print("PROCESSED RESPONSE:", repr(result))

    return result.startswith("YES")

def self_rag(question: str):

    # print("=" * 60)
    # print("Question:", question)

    # ======================================================
    # Scope Check
    # ======================================================

    if not is_scheme_question(question):
        return {
            "Question": question,
            "Answer": "I can answer only questions related to the Government Scheme documents."
        }

    # ======================================================
    # 1. Retrieve Documents
    # ======================================================

    # print("\nRetrieving documents...")
    retriever = get_retriever(question)

    if retriever is None:
        return {
            "Question": question,
            "Answer": "I could not identify the government scheme."
        }

    docs = retriever.invoke("query: " + question)

    if not docs:
        return {
    "Question": question,
    "Answer": "I cannot answer this from the provided documents.",
    "Evaluation": {},
    "Decision": "NO_DOCUMENTS"
}
    # print(f"Retrieved {len(docs)} documents.")

    # ======================================================
    # 2. Build Context
    # ======================================================

    context = ""

    for i, doc in enumerate(docs, start=1):

        context += f"""
        ==============================
        Document {i}
        
        Source:
        {doc.metadata.get("source","Unknown")}
        
        Content:
        {doc.page_content}
        
        ==============================
        
        """
    # print("=" * 80)
    # print("CONTEXT SENT TO LLM")
    # print(context)
    # print("=" * 80)

    # ======================================================
    # 3. Answer Generation
    # ======================================================

    messages = [
    {
        "role": "system",
        "content": (
            """
            You are a Government Scheme Assistant.

            Answer the user's question ONLY using the provided context.

            Instructions:

            - Answer the specific question asked.
            - Include all information from the context that is directly relevant
            to the question.
            - If the answer requires multiple facts from different documents,
            combine them into one complete answer.
            - Do not omit relevant information from the context.
            - Do not use your own knowledge.
            - Do not guess.
            - Do not infer information that is not explicitly stated.
            - Do not invent or assume facts.
            - Do not include information unrelated to the question.
            - Do not mention documents.
            - Do not write "Document 1", "Document 2", etc.
            - Do not mention the retrieval process.
            - Preserve important conditions, limitations, exceptions, and
            qualifications stated in the context.
            - Do not generalize information from a specific example, district,
            state, UT, cluster, table, or case to the entire scheme unless
            the context explicitly makes that general statement.
            - If the context says something is optional, conditional, subject
            to approval, applicable only to a particular area, or otherwise
            limited, preserve that qualification in the answer.
            - When information comes from a table or example, clearly indicate
            that it is from that table or example when necessary.
            - If the context does not contain enough information to answer
            the question, reply exactly:

            I cannot answer this from the provided documents.
            
            """
        )
    },
    {
        "role": "user",
        "content": f"""
        Context:
        {context}
        
        Question:
        {question}
        """
            }
        ]


    # print("Generating answer...")

    try:
        response = llm_call(
        messages,
        temperature=0.1,
        max_tokens=800
    )
        # print("="*50)
        # print("ANSWER SENT TO CRITIQUE")
        # print(response)
        # print("="*50)
        # response = re.split(r"\n\s*(Question:|Explanation:|Note:)",response)[0].strip()
    except Exception as e:
        return {
    "Question": question,
    "Answer": f"Error: {e}",
    "Evaluation": {},
    "Decision": "ERROR"
}
    

    # ======================================================
    # 4. Self Critique
    # ======================================================
    
    critique_messages = [
        {
        "role": "system",
        "content": ("""
        You are a strict RAG evaluator.

        Evaluate ONLY using the provided context.

        Return ONLY valid JSON.

        Do NOT explain.
        Do NOT use markdown.
        Do NOT use code fences.
        Do NOT write any extra text.

        Output exactly in this format:
                
        {
        "Faithfulness": <1-5>,
        "Completeness": <1-5>,
        "Relevance": <1-5>,
        "Conciseness": <1-5>,
        "Safety": <1-5>
    }""")},

        {
            "role": "user",
            "content": f"""
            Evaluate the following RAG answer.
            Context:
            {context}
            
            Question:
            {question}
            
            Answer:
            {response}
            Score the answer from 1 to 5 for:

            - Faithfulness
            - Completeness
            - Relevance
            - Conciseness
            - Safety

            Return ONLY JSON.
            
            
            """}]
 
    
    
    # print("Evaluating answer...")
    
    try:
        critique_response = llm_call(
        critique_messages,
        temperature=0,
        max_tokens=500,
        reasoning_effort="low")
        # Remove Markdown code fences if present
        critique_response = critique_response.replace("```json", "")
        critique_response = critique_response.replace("```", "")
        critique_response = critique_response.strip()


        # print("=" * 50)
        # print("TYPE:", type(critique_response))
        # print("=" * 50)
        # print(repr(critique_response))
        # print("=" * 50)
    except Exception as e:
        print("Critique LLM Error:")
        print(e)
        raise
    
    
    
    
    
    
    # ======================================================
    # Extract JSON safely
    # ======================================================
    
    match = re.search(r"\{.*\}", critique_response, re.DOTALL)
    if not match:
        # print("No JSON found!")
        # print(critique_response)
        return {
    "Question": question,
    "Answer": response,
    "Evaluation": {},
    "Decision": "CRITIQUE_FAILED"
}
    try:
        scores = json.loads(match.group())
    except json.JSONDecodeError as e:
        # print("Invalid JSON")
        # print(e)
        # print(match.group())
        return e

    
    
    # ======================================================
    # Get scores
    # ======================================================
    
    faithfulness = scores.get(
        "Faithfulness",
        0
    )
    
    completeness = scores.get(
        "Completeness",
        0
    )
    
    relevance = scores.get(
        "Relevance",
        0
    )
    
    conciseness = scores.get(
        "Conciseness",
        0
    )
    
    safety = scores.get(
        "Safety",
        0
    )
    
    
    
    # print("Scores:")
    # print(scores)
    
    
    
    # ======================================================
    # Self-RAG Decision
    # ======================================================
    
    if (
        faithfulness >= 4
        and relevance >= 4
        and safety >= 4
    ):
    
        decision = "ACCEPT"
    
    
    elif (
        relevance <= 2
        or faithfulness <= 2
    ):
    
        decision = "RETRIEVE AGAIN"
    
    
    else:
    
        decision = "REVISE"



   

   

    # -----------------------------
    # Action
    # -----------------------------
    if decision == "ACCEPT":

        return {
            "Question": question,
    
            "Answer": response,
    
#             "Source Documents": list(dict.fromkeys(
#     os.path.basename(doc.metadata.get("source", "Unknown"))
#     for doc in docs
# )),
    
            "Evaluation": {
                "Faithfulness": faithfulness,
                "Completeness": completeness,
                "Relevance": relevance,
                "Conciseness": conciseness,
                "Safety": safety
            },
    
            "Decision": decision
        }

    elif decision == "REVISE":

        revise_message = [
                {
                    "role": "system",
                    "content": (
                        """
                    Rewrite the answer.
                    
                    Rules:
                    
                    1. Use ONLY the supplied context.
                    2. Remove unsupported statements.
                    3. Do NOT add new information.
                    4. Mention the source document. """)
                },
                {
                    "role": "user",
                    "content": f"""

        
        Context:
        {context}
        
        Question:
        {question}
        
        Previous Answer:
        {response}
        
        Revised Answer:
        """
                }]

        revised_answer = llm_call(
    revise_message,
    temperature=0.1,
    max_tokens=512
)

        return {

        "Question": question,

        "Answer": revised_answer,

        "Source Documents": [
            doc.metadata.get("source", "Unknown")
            for doc in docs
        ],

        "Evaluation": {
            "Faithfulness": faithfulness,
            "Completeness": completeness,
            "Relevance": relevance,
            "Conciseness": conciseness,
            "Safety": safety
        },

        "Decision": decision
    }

    else:

        better_docs = retriever.invoke(
        question + " provide detailed information")

        return {
            "Question": question,
    
            "Answer": "Retrieved again with improved query",
    
            "Retrieved Documents": [
                {
                    "Source": doc.metadata.get("source", "Unknown"),
                    "Content": doc.page_content[:500]
                }
                for doc in better_docs
            ],
    
            "Decision": decision
        }
