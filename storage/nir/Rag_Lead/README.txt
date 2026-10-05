Provide a complete Python code example using LangChain and Chroma to implement pre-retrieval metadata filtering for document trust scores.

Here is a complete, runnable Python implementation using langchain-chroma and chromadb. This script demonstrates how pre-retrieval metadata filtering blocks low-trust and poisoned documents directly at the vector database level before the LLM sees them.   
GeeksforGeeks

Prerequisites

Make sure you have the required libraries installed:
Bash

pip install langchain-chroma langchain-core chromadb