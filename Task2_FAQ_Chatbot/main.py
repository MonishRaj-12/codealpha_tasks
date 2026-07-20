import spacy
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Initialize the FastAPI app variable (Uvicorn looks for this name!)
app = FastAPI(title="Library FAQ Chatbot API")

# Enable communication between the HTML page and the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

nlp = spacy.load("en_core_web_sm")

# 2. Your 50 Library FAQ Statements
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
        "question": "Can external visitors or alumni use the library management system?",
        "answer": "Alumni and guests can apply for a visitor pass at the front desk. They receive restricted login access to browse catalog systems inside the campus library."
    },
    {
        "question": "How do I update my registered phone number or email address?",
        "answer": "Go to 'Account Settings' on the dashboard, modify your contact fields, and verify the changes using the OTP sent to your device."
    },
    {
        "question": "Can I use my library account across different campus branches?",
        "answer": "Yes, your digital library profile is universally active across all interconnected departmental libraries on campus."
    },
    {
        "question": "What happens if my membership account profile expires?",
        "answer": "Membership automatically renews at the start of each academic year. If it shows expired mid-term, visit the administration desk to clear pending documentation."
    },
    {
        "question": "How do I view my historical logs of all previously borrowed books?",
        "answer": "Open your dashboard and select the 'Borrowing History' tab to view a complete ledger of all past transactions, dates, and returns."
    },
    {
        "question": "Can two family members share a single library membership card?",
        "answer": "No, library accounts are strictly non-transferable. Sharing cards may lead to temporary account suspension."
    },
    {
        "question": "How can I deactivate or close my library account?",
        "answer": "Submit an account closure request through the portal. All borrowed items must be returned and outstanding fines cleared before deactivation."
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
        "question": "How do I filter search results by specific departments or fields?",
        "answer": "Use the advanced search sidebar to filter results by publication year, language, document format, or specific engineering departments."
    },
    {
        "question": "What should I do if a book shows 'Available' but isn't on the shelf?",
        "answer": "Note the call number and bring it to the library assistant. The item might be mis-shelved, in the processing bin, or undergoing internal tracking."
    },
    {
        "question": "How can I find newly added books or recent arrivals in the catalog?",
        "answer": "Click on the 'New Arrivals' banner on the main dashboard tab to see a filtered view of all items cataloged within the last 30 days."
    },
    {
        "question": "Can I search for books using an external barcode or ISBN scanner?",
        "answer": "Yes, if using our mobile view or dynamic portal, you can click the camera icon inside the search input box to scan a physical book's barcode directly."
    },
    {
        "question": "What does the status 'In Technical Processing' mean for a book?",
        "answer": "It means the book has been acquired but is currently undergoing indexing, labeling, and barcode stamping before being moved to public shelves."
    },
    {
        "question": "How do I look up research papers or physical conference journals?",
        "answer": "Switch the search toggle from 'Books' to 'Journals & Periodicals' on the search page to run queries on our journal databases."
    },
    {
        "question": "Can I save specific books to a personal wishlist or collection list?",
        "answer": "Yes, click the bookmark icon next to any search result to save it to your custom 'My Favorites' list for easy referencing later."
    },
    {
        "question": "Why are some reference materials marked as non-circulating items?",
        "answer": "Rare manuscripts, encyclopedias, dictionaries, and heavy reference volumes are marked non-circulating and cannot leave the library premises."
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
        "question": "Will I receive alerts when a reserved book becomes available?",
        "answer": "Yes, an automated email notification is sent as soon as the item is checked back in. The book will be kept at the reservation counter for 48 hours."
    },
    {
        "question": "Can I cancel a book reservation hold that I no longer need?",
        "answer": "Yes, go to the 'Active Holds' tab on your dashboard panel, find the book reference, and click 'Cancel Hold Request'."
    },
    {
        "question": "Can I borrow a book on behalf of a friend or classmate?",
        "answer": "No, transactions require checking matching profile photos or biometric verification at the kiosk counter for security."
    },
    {
        "question": "What is the process to issue books from the reference section?",
        "answer": "Reference section books cannot be checked out overnight. They can only be issued for short-term in-library reading by logging them at that section desk."
    },
    {
        "question": "How do I check out a book using the automated self-service kiosk?",
        "answer": "Scan your digital student ID barcode at the kiosk reader, place your books on the scanning bed to read their RFID tags, and confirm the screen prompt."
    },
    {
        "question": "What is the penalty fee layout for late book returns?",
        "answer": "A standard overdue fine of ₹5 per day is automatically applied to your account ledger for every day an item is kept past its due date."
    },
    {
        "question": "How can I pay my outstanding library fine online?",
        "answer": "Go to the 'Fines & Payments' section on the dashboard, click 'Pay Now', and clear your balance using payment gateways like UPI, debit card, or net banking."
    },
    {
        "question": "Will an outstanding overdue fine block me from borrowing new items?",
        "answer": "Yes, if your accumulated outstanding balance exceeds ₹100, borrowing privileges are automatically frozen by the system until it is cleared."
    },
    {
        "question": "What should I do if I lose or accidentally damage a borrowed book?",
        "answer": "Report it immediately to the help desk. You must either purchase an identical new copy of the same edition or pay 150% of the market value as a replacement fee."
    },
    {
        "question": "Is there a grace period after the due date before fines accrue?",
        "answer": "No, fines calculate automatically from the exact day following the due date at midnight."
    },
    {
        "question": "Can I appeal an automated fine if I was sick or absent?",
        "answer": "Yes, you can submit a written medical waiver or official college permission letter to the Chief Librarian for verification and manual fine waiver adjustment."
    },
    {
        "question": "How do I know if I have any pending overdue books?",
        "answer": "The system sends automated email alerts 2 days before the deadline, on the due date, and weekly if the item becomes overdue."
    },
    {
        "question": "What happens if a student refuses to clear their accumulated fines?",
        "answer": "Unpaid library balances are forwarded to the university finance office and can block your semester registration or final graduation clearance certificate."
    },
    {
        "question": "Can I pay a fraction of my fine balance to partially restore borrowing rules?",
        "answer": "Partial fine payments are allowed, but your total remaining balance must drop below ₹100 to automatically unblock borrowing controls."
    },
    {
        "question": "Does the system charge extra fine rates during weekend holidays?",
        "answer": "No, if the return date falls on an official scheduled university holiday, fines do not increment for that closed calendar window."
    },
    {
        "question": "How do I access digital e-books and online journals?",
        "answer": "Navigate to the 'Digital Repository' link on the sidebar menu, click the relevant online database provider, and log in with your system credentials."
    },
    {
        "question": "Can I log into the digital library databases from my home network?",
        "answer": "Yes, remote access is supported via our integrated EZproxy login gateway. Simply log in through the portal without needing a manual VPN."
    },
    {
        "question": "How do I book a private group discussion room or study cabin?",
        "answer": "Go to the 'Facility Booking' panel, select an open time slot and a room number, add your project group members' IDs, and submit to reserve for up to 2 hours."
    },
    {
        "question": "How do I connect my laptop to the high-speed library Wi-Fi?",
        "answer": "Select the network named 'Library-WiFi-Secure', open your browser to view the login redirect page, and enter your main library account credentials."
    },
    {
        "question": "Is printing, scanning, or photocopying equipment available inside the library?",
        "answer": "Yes, multi-functional network printers are located on the ground floor. You can send print tasks directly from your student portal profile account."
    },
    {
        "question": "What are the standard operating hours of the library campus?",
        "answer": "The physical library stands open from 8:00 AM to 8:00 PM on weekdays, and 9:00 AM to 4:00 PM on Saturdays. It remains closed on Sundays."
    },
    {
        "question": "How do I submit an acquisition request for a new book book title?",
        "answer": "Go to 'Purchase Requests' on your portal dashboard page, provide details like title, author name, and publishing year, and click submit for approval."
    },
    {
        "question": "Can I download full text PDFs of thesis papers from the repository?",
        "answer": "Yes, approved institutional repository research assets allow downloading for private educational review and citation use."
    },
    {
        "question": "What should I do if I experience network timeout errors during database searches?",
        "answer": "Clear your browser cache data or log out and back into the portal link. If the problem persists, contact the digital library cell room."
    },
    {
        "question": "Are plug points and charging terminals accessible at study tables?",
        "answer": "Yes, all reading desks on floors 2 and 3 feature dedicated electrical power points and network LAN sockets for study setups."
    }
]

faq_questions = [item["question"] for item in FAQ_DATA]
faq_answers = [item["answer"] for item in FAQ_DATA]

def preprocess_text(text: str):
    doc = nlp(text.lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    return " ".join(tokens)

preprocessed_faqs = [preprocess_text(q) for q in faq_questions]

class QueryModel(BaseModel):
    text: str

# 3. The Backend API Route
@app.post("/chat")
async def chat(query: QueryModel):
    user_input = query.text
    clean_query = preprocess_text(user_input)
    
    all_texts = preprocessed_faqs + [clean_query]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    faq_vectors = tfidf_matrix[:-1]
    query_vector = tfidf_matrix[-1]
    
    similarities = cosine_similarity(query_vector, faq_vectors).flatten()
    best_match_idx = similarities.argmax()
    highest_score = similarities[best_match_idx]
    
    confidence = round(float(highest_score) * 100, 1)
    
    if highest_score < 0.25:
        return {"answer": "I'm sorry, I couldn't find a matching answer in our database. Could you please rephrase?", "confidence": confidence}
        
    return {"answer": faq_answers[best_match_idx], "confidence": confidence}