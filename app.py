from dotenv import load_dotenv
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import CharacterTextSplitter

from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
import os # To check for API key availability


def main():
    # Load environment variables. Assumes GEMINI_API_KEY is set in .env
    load_dotenv()
    
    # Check if the Gemini API Key is available
    if not os.getenv("GEMINI_API_KEY"):
        st.error("🚨 GEMINI_API_KEY not found. Please set it in your .env file or environment.")
        return
    
    st.set_page_config(page_title="Ask your PDF (Powered by Gemini)")
    st.header("Ask your PDF 💬")
    
    # --- File Upload and Text Processing ---
    pdf = st.file_uploader("Upload your PDF", type="pdf")
    
    if pdf is not None:
        # Use session state to store the knowledge base and avoid reprocessing on every interaction
        if 'knowledge_base' not in st.session_state or st.session_state.pdf_name != pdf.name:
            st.session_state.pdf_name = pdf.name
            
            # Extract the text
            pdf_reader = PdfReader(pdf)
            text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
                
            # Split the text into chunks
            text_splitter = CharacterTextSplitter(
                separator="\n",
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_text(text)
            
            # Create the knowledge base
            with st.spinner("Creating knowledge base..."):

                embeddings = GoogleGenerativeAIEmbeddings(model="text-embedding-004") 
                st.session_state.knowledge_base = FAISS.from_texts(chunks, embeddings)
            st.success("Knowledge base created! Ready to answer questions.")
        
        knowledge_base = st.session_state.knowledge_base
        
        # --- User Input and Q&A ---
        user_question = st.text_input("Ask a question about your PDF:")
        
        if user_question:
            # Retrieve relevant documents
            docs = knowledge_base.similarity_search(user_question)
            
            # Initialize Gemini Chat Model
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0)
            
            # Load QA Chain
            chain = load_qa_chain(llm, chain_type="stuff")
            
            # Run the chain and display the response
          
            with st.spinner("✨ Generating answer..."):
                response = chain.run(input_documents=docs, question=user_question)
                
            st.write(response)

if __name__ == '__main__':
    main()