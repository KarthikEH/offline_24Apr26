import os
import re
from pathlib import Path
from dotenv import load_dotenv

from neo4j import GraphDatabase
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from tenacity import retry, stop_after_attempt, wait_exponential

# 1. Load environment variables
load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not all([GOOGLE_API_KEY, NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD]):
    raise ValueError("Missing environment variables in .env file.")

# 2. FAQ Parsing Logic
def parse_faq(file_path: str) -> list[dict]:
    faqs = []
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return faqs
    with open(file_path, "r") as f:
        content = f.read()
    blocks = content.split("Q: ")
    for block in blocks:
        block = block.strip()
        if not block or "A: " not in block: continue
        parts = block.split("A: ", 1)
        faqs.append({"question": parts[0].strip(), "answer": parts[1].strip()})
    print(f"Parsed {len(faqs)} FAQ entries.")
    return faqs

def extract_topic(question: str) -> str:
    topic = question
    for prefix in ["What is an ", "What is a ", "What is "]:
        if topic.startswith(prefix):
            topic = topic[len(prefix):]
            break
    return topic.rstrip("?").strip()

# 3. Neo4j Operations
def clear_graph(driver):
    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("Cleared existing graph data.")

def push_faqs_to_graph(driver, faqs: list[dict]):
    with driver.session() as session:
        for faq in faqs:
            topic = extract_topic(faq["question"])
            cypher = """
                MERGE (t:Topic {name: $topic})
                CREATE (q:FAQ {question: $question})
                CREATE (a:Answer {text: $answer})
                CREATE (t)-[:HAS_FAQ]->(q)
                CREATE (q)-[:HAS_ANSWER]->(a)
            """
            session.run(cypher, topic=topic, question=faq["question"], answer=faq["answer"])
    print(f"Pushed {len(faqs)} FAQs to Neo4j.")

def search_graph(driver, user_query: str) -> list[dict]:
    stop_words = {"what", "is", "a", "an", "the", "how", "does", "i", "to", "tell", "me", "about"}
    words = re.findall(r'\w+', user_query.lower())
    keywords = [w for w in words if w not in stop_words and len(w) > 1]
    results = []
    with driver.session() as session:
        for keyword in keywords:
            cypher = """
                MATCH (t:Topic)-[:HAS_FAQ]->(q:FAQ)-[:HAS_ANSWER]->(a:Answer)
                WHERE toLower(q.question) CONTAINS toLower($keyword)
                   OR toLower(t.name) CONTAINS toLower($keyword)
                RETURN t.name AS topic, q.question AS question, a.text AS answer
            """
            records = session.run(cypher, keyword=keyword)
            for record in records:
                entry = {"topic": record["topic"], "question": record["question"], "answer": record["answer"]}
                if entry not in results: results.append(entry)
    return results

# 4. Google Gemini RAG Chain
def create_rag_chain():
    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-latest",
        temperature=0,
        google_api_key=GOOGLE_API_KEY
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a helpful assistant. Answer the question using ONLY the context provided.
        
=== Context ===
{context}
===============

User Question: {question}
Answer:"""
    )
    return prompt | llm

# Robust retry logic for API quota limits
@retry(
    stop=stop_after_attempt(3), 
    wait=wait_exponential(multiplier=1, min=5, max=15),
    before_sleep=lambda retry_state: print(f"⚠️ API issue or Quota hit. Retrying in {retry_state.next_action.sleep}s...")
)
def ask_question(driver, chain, user_question: str) -> str:
    results = search_graph(driver, user_question)
    
    if results:
        context = "\n\n".join([f"Topic: {r['topic']}\nQ: {r['question']}\nA: {r['answer']}" for r in results])
    else:
        context = "(No info in graph)"

    print(f"  [Graph Search] Found {len(results)} entries")
    
    # Get the raw response from Gemini
    raw_response = chain.invoke({"context": context, "question": user_question})
    
    # --- BRUTE FORCE TEXT EXTRACTION ---
    # Convert whatever Gemini sent us into a string
    response_str = str(raw_response)
    
    # Use Regex to find the text after 'text':
    # This looks for 'text': 'ANYTHING' and grabs the ANYTHING part
    import re
    match = re.search(r"'text':\s*\"(.*?)\"|'text':\s*'(.*?)'", response_str)
    
    if match:
        # Return whichever group (single or double quotes) matched
        clean_text = match.group(1) or match.group(2)
        # Clean up escaped newlines if they exist
        return clean_text.replace('\\n', '\n')
    
    # Fallback if regex fails: Check for .content
    if hasattr(raw_response, 'content'):
        return raw_response.content

    return response_str

# 5. Main Execution
def main():
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))
    
    # Ensure file exists
    faq_file = os.path.join(os.path.dirname(__file__), "FAQ.txt")
    faqs = parse_faq(faq_file)
    
    # Refresh Graph
    clear_graph(driver)
    push_faqs_to_graph(driver, faqs)

    chain = create_rag_chain()
    print("\n" + "="*35)
    print("Gemini Knowledge Graph RAG Ready!")
    print("="*35 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue
            
            answer = ask_question(driver, chain, user_input)
            print(f"\nAssistant: {answer}\n")
            
        except Exception as e:
            print(f"\n❌ Final Quota Exceeded or Error: {e}")
            break

    driver.close()

if __name__ == "__main__":
    main()