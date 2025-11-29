from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated

load_dotenv()

chat_model = ChatOpenAI()

class Analysis(TypedDict):
    summary: Annotated[str, "A brief summary of the review"]
    sentiment: Annotated[str, "Return the sentiment of the review, either positive, mixed or negative"]

structured_model = chat_model.with_structured_output(Analysis)

response = structured_model.invoke("""The new café downtown offers excellent coffee but has slow service. The ambiance is cozy with rustic decor, making it a great spot to relax. However, the limited food options are disappointing.""")

print("Summary: ", response['summary'])
print("Sentiment: ", response['sentiment'])