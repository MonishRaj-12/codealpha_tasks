import streamlit as st
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load spaCy's English model safely
@st.cache_resource
def load_nlp():
    return spacy.load("en_core_web_sm")

nlp = load_nlp()

# 2. Library Management System FAQ Dataset
FAQ_DATA = [
    {
        "question": "How do I create a new library account?",
        "answer": "You can sign up online through the portal's 'Register' page or visit the library desk with your student/staff ID card to activate your account."
    },
    {
        "question": "What should I do if I forget my account password?",
        "answer": "Click the 'Forgot Password' link on the login page to reset it via your registered email, or request a reset at the help desk."
    },
    {
        "question": "How can I check my current account profile and status?",
        "answer": "Log in to the portal and navigate to the 'My Dashboard' section to see your personal details, active status, and tier privileges."
    },
    {
        "question": "How can I search for a specific book in the library catalog?",
        "answer": "Enter the book title, author name, keyword, or ISBN into the main search bar on the homepage to query the database catalog instantly."
    },
    {
        "question": "What is a library call number and where do I find it?",
        "answer": "A call number is the alphanumeric shelf location code displayed next to the book details in your search results. It helps you locate physical books on shelves."
    },
    {
        "question": "What is the maximum number of books I can borrow simultaneously?",
        "answer": "Undergraduate students can borrow 3 books, postgraduate students can borrow 5, and faculty members can hold up to 10 books at a time."
    },
    {
        "question": "What is the standard allocation period for borrowed books?",
        "answer": "Regular books are issued for a duration of 14 days. Faculty members receive an extended allocation period of 30 days."
    },
    {
        "question": "How do I renew an issued book online before the deadline?",
        "answer": "Log into your account dashboard, go to the 'Issued Books' list, and click 'Renew' next to the book. You can renew up to two times."
    },
    {
        "question": "Why am I unable to renew my currently borrowed book?",
        "answer": "Online renewal fails if the item has reached its maximum renewal count, your account has heavy fines, or another student has placed a hold on it."
    },
    {
        "question": "How do I place a hold or reserve a book that is checked out?",
        "answer": "Search for the book in the catalog, open its detailed view page, and click the 'Place Hold' button. You will be placed in the request queue."
    },
    {
        "question": "What the penalty fee layout for late book returns?",
        "answer": "A standard overdue fine of ₹5 per day is automatically applied to your account ledger for every day an item is kept past its due date."
    },
    {
        "question": "How can I pay my outstanding library fine online?",
        "answer": "Go to the 'Fines & Payments' section on the dashboard, click 'Pay Now', and clear your balance using payment gateways like UPI, debit card, or net banking."
    },
    {
        "question": "How do I access digital e-books and online journals?",
        "answer": "Navigate to the 'Digital Repository' link on the sidebar menu, click the relevant online database provider, and log in with your system credentials."
    },
    {
        "question": "How do I book a private group discussion room or study cabin?",
        "answer": "Go to the 'Facility Booking' panel, select an open time slot and a room number, add your project group members' IDs, and submit to reserve for up to 2 hours."
    },
    {
        "question": "What are the standard operating hours of the library campus?",
        "answer": "The physical library stands open from 8:00 AM to 8:00 PM on weekdays, and 9:00 AM to 4:00 PM on Saturdays. It remains closed on Sundays."
    }
]

faq_questions = [item["question"] for item in FAQ_DATA]
faq_answers = [item["answer"] for item in FAQ_DATA]

# 3. NLP Preprocessing (Tokenization & Cleaning)
def preprocess_text(text):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(tokens)

# Clean the FAQ database questions ahead of time
preprocessed_faqs = [preprocess_text(q) for q in faq_questions]

# 4. Matching Logic using Cosine Similarity
def get_bot_response(user_query, threshold=0.25):
    clean_query = preprocess_text(user_query)

    # Combine FAQ vectors with user input vector
    all_texts = preprocessed_faqs + [clean_query]

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    faq_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]

    # Calculate how close the vectors are mathematically
    similarities = cosine_similarity(query_vector, faq_vectors).flatten()
    best_match_idx = similarities.argmax()

    # Return answer if it passes the threshold, otherwise trigger fallback response
    if similarities[best_match_idx] < threshold:
        return "I'm sorry, I couldn't find a matching answer in our FAQs. Could you try rephrasing your question?"

    return faq_answers[best_match_idx]

# 5. Streamlit Chat Interface
st.set_page_config(page_title="Library FAQ Chatbot", page_icon="📚")
st.title("📚 Library FAQ Support Chatbot")
st.caption("CodeAlpha AI Internship - Task 2")[cite: 1]

# Keep message history across page updates
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! Ask me anything about book borrowing, online renewals, fines, or digital resources."}
    ]

# Print existing chat messages on screen
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# Listen for new message submissions
if user_input := st.chat_input("Type your question here..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)

    # Get matching answer
    response = get_bot_response(user_input)

    # Display assistant response
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.write(response)