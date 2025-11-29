from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional

load_dotenv()
chat_model = ChatOpenAI()

class Review(TypedDict):
    features: Annotated[list[str], "Describe the features from the review."]
    cons: Annotated[Optional[list[str]], "Describe the cons from the review."]
    decision: Annotated[list[str], "Also give the overall summary whether to purchase or not."]
    sentiment: Annotated[str, "Write the sentiment of the review either positive, negative or mixed."]

structured_model = chat_model.with_structured_output(Review)
text_review = """The iPhone 16 Pro showcases Apple's new A18 Pro chip with groundbreaking performance and an innovative thermal design that prevents overheating. Its 6.3-inch Always-On ProMotion display delivers stunning brightness up to 3000 nits, while the titanium frame makes it surprisingly lightweight. The revamped camera system introduces 5x optical zoom and computational photography upgrades, though low-light performance still lags behind some Android flagships. Battery life sees a 20% improvement, but the $999 starting price may deter budget-conscious buyers. The new customizable Action Button and iOS 18's AI features are welcome additions, though the USB-C port remains limited to USB 2.0 speeds.
"""
response = structured_model.invoke(text_review)

print("Features: ", response["features"])
print("cons: ", response["cons"])
print("sentiment: ", response["sentiment"])
print("decision to buy: ", response["decision"])

