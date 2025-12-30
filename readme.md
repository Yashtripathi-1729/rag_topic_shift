RAG based topic shift 

To run this first create an env (I used python 3.10 for the development)
Make sure you have downloaded the python 3.10 have setup the env variables and your path variables

In the terminal (for windows)

py -3.10 -m venv env 
env/Scripts/Activate.ps1 
pip install -r requirements.txt

The env is activae and the dependencies have been installed .

Now we have to create the vector store 

In my code I have used the path 
"C:/Users/Yash Tripathi/intraintel/chroma_db" 
For the chroma db persistent directory 
Make sure you switch it to ./chroma_db in the config.py 

Run python ingest.py 

Vector Store have been created 

As i have used my own Open AI API key for the RAG so I have initialised the varible OPENAI_API_KEY in config.py 
You can use your own API key for the inferencing or contact me instead for the API key 

Now we can create a local end point for the chatbot using gradio 

Run python gradio_app.py 

Local link appears http://127.0.0.1:7860


Improvements Required:

Due to time constraint have used only few documents for the vector store
Which might facilitates only few domain like (Transformer , NLP , NLTK)
Have not experimented different chuck size or chunking strategies for better accuracy of retrieval of the documents 
Implementation of fine guardrail have not been done 
Using Different Vector Store like Milvus DB will reduce the latency and increase the accuracy 

