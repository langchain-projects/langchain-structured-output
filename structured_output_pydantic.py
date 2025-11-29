from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import Optional, Literal
from dotenv import load_dotenv

class Review(BaseModel):
    features: list[str] = Field(description="Describe the features from the review.")
    cons: Optional[list[str]] = Field(default= None, description="Describe the cons from the review.")
    sentiment: Literal["positive", "negative"] = Field(description="Write the sentiment of the review either " \
    "positive, negative ")
    reviewer: Optional[str] = Field(default=None, description="Write the name of the reviewer.")

load_dotenv()
chat_model = ChatOpenAI()

structured_model = chat_model.with_structured_output(Review)
review_text = """The iPhone 16 Pro showcases Apple's new A18 Pro chip with groundbreaking performance and an innovative thermal design that prevents overheating. Its 6.3-inch Always-On ProMotion display delivers stunning brightness up to 3000 nits, while the titanium frame makes it surprisingly lightweight. The revamped camera system introduces 5x optical zoom and computational photography upgrades, though low-light performance still lags behind some Android flagships. Battery life sees a 20% improvement, but the $999 starting price may deter budget-conscious buyers. The new customizable Action Button and iOS 18's AI features are welcome additions, though the USB-C port remains limited to USB 2.0 speeds.

--By Gaurav Bisht
"""

response = structured_model.invoke(review_text)
print("Features: ", response.features)
print("Cons: ", response.cons)
print("Sentiment: ", response.sentiment)
print("Reviewer Name: ", response.reviewer)
