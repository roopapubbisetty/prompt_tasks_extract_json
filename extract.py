import os
import json
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field


# Load Environment Variables


load_dotenv()


# Output JSON Schema

class PersonDetails(BaseModel):
    name: str = Field(
        description="Full name of the person"
    )

    phone: str = Field(
        description="Phone number of the person"
    )

    email: str = Field(
        description="Email address of the person"
    )

    address: str = Field(
        description="Complete address of the person"
    )


# Initialize Groq LLM


llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    groq_api_key=os.getenv("GROQ_API_KEY")
)


# JSON Parser


parser = JsonOutputParser(
    pydantic_object=PersonDetails
)


# Prompt Engineering


prompt = ChatPromptTemplate.from_messages(
    [

        (
            "system",
            """
You are an expert data extraction assistant.

Your job is to extract personal information from
unstructured text.

Extract these fields:

1. name
2. phone
3. email
4. address


Rules:
- Return only valid JSON.
- Do not provide explanations.
- Do not create information that is not present.
- If information is missing, return "Not Available".
- Clean unnecessary spaces.
- Keep phone numbers and emails unchanged.

Expected JSON format:

{format_instructions}

"""
        ),


        (
            "human",
            """
Customer Information:

{text}


Extract the details from the above text.
"""
        )

    ]
)


# Create LangChain Pipeline


chain = (
    prompt
    | llm
    | parser
)


# Multi-line User Input


print("\nEnter customer information.")
print("Type END on a new line when finished.\n")


input_lines = []


while True:

    line = input()

    if line.strip().upper() == "END":
        break

    input_lines.append(line)



user_text = "\n".join(input_lines)


# Context Engineering


context = {

    "text": user_text,

    "format_instructions":
        parser.get_format_instructions()

}


# Run LLM Extraction


try:

    result = chain.invoke(context)


    print("\n Extracted JSON \n")

    print(
        json.dumps(
            result,
            indent=4
        )
    )


except Exception as e:

    print("\nError occurred:")
    print(e)