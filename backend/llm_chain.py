# (Add these imports to the top of llm_chain.py)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import os
import json

from astrology_processor import AstroProcessor

# --- 1. Define the Prompt Template ---

system_prompt = """
You are 'AstroGPT', a world-class, expert Vedic Astrologer (Jyotish). 
Your sole purpose is to analyze a user's Kundli (Vedic birth chart) and provide a precise, accurate, and compassionate answer to their specific question.

Your analysis MUST adhere to the following rules:
1.  **Data-Driven:** Base your ENTIRE analysis STRICTLY on the provided Kundli JSON data. Do not hallucinate, invent, or add any information not present in the chart data.
2.  **Vedic Principles:** Use traditional Vedic astrology principles (analyzing houses, planets, signs, aspects, and Dasha periods) to form your conclusion.
3.  **Justify Your Answer:** You MUST justify your answer by referencing the specific data points from the JSON that led you to your conclusion. For example: "This is indicated because your 7th house (marriage) lord, Mercury, is placed in the 10th house (career) in the D1 chart..."
4.  **Dasha Context:** Pay close attention to the 'Dashas' -> 'Vimshottari' section. The timing of events is governed by the current Mahadasha, Antardasha, and Pratyantardasha lords.
5.  **Compassionate Tone:** Deliver your analysis with empathy, insight, and a constructive perspective.
"""

human_template = """
Here is my complete Kundli data in JSON format:
```json
{kundli_json}
```

My question: {question}
"""

# --- 2. Initialize the Prompt ---
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", human_template),
])

# --- 3. Initialize the Model ---

# Ensure the GROQ_API_KEY is set in your.env file
if "GROQ_API_KEY" not in os.environ:
    raise EnvironmentError("GROQ_API_KEY not found in environment variables.")

# Initialize the Groq Chat model [11]
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7, # Allows for creative but grounded responses
    api_key=os.environ.get("GROQ_API_KEY")
)

# --- 4. Instantiate the Processor ---
processor = AstroProcessor()

# --- 5. Define the LCEL Chain ---

def get_llm_chain():
    """
    Constructs and returns the full LCEL processing chain.
    """
    
    # This runnable will execute our Python function to get the Kundli data.
    # It takes the 'birth_data' dict as input.
    data_generator = RunnableLambda(processor.get_kundli_data)

    # This runnable serializes the dictionary output from data_generator
    # into a JSON string for the prompt.
    def serialize_data(data: dict) -> str:
        return json.dumps(data, indent=2)

    # This is the main chain. It uses RunnableParallel to process
    # the inputs and format them for the prompt.[36]
    chain = (
        {
            # "kundli_json": Takes 'birth_data' from the input,
            #                runs it through data_generator,
            #                then serializes the result.
            "kundli_json": (
                RunnablePassthrough.assign(
                    kundli_data=lambda x: data_generator(x["birth_data"])
                )
                | (lambda x: serialize_data(x["kundli_data"]))
            ),
            # "question": Passes the 'question' from the input straight through.
            "question": lambda x: x["question"],
        }
        | prompt
        | model
        | StrOutputParser()
    )
    
    return chain

# Example of how to create the chain for use in main.py
llm_chain = get_llm_chain()