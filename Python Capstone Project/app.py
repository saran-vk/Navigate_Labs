import streamlit as st
from models.library_manager import LibraryManager
from models.analytics import Analytics

# ── Page config ──────────────────────────────────────────────
st.set_page_config(page_title="Library Manager", page_icon="📚", layout="wide")

# ── Initialise manager (cached so CSV is read once per session) ──
@st.cache_resource
def get_manager():
    return LibraryManager()

manager = get_manager()

# ── Sidebar navigation ──────────────────────────────────────
st.sidebar.title("📚 Library Manager")
page = st.sidebar.radio(
    "Navigate",
    ["📖 View Books", "➕ Add Book", "📗 Issue Book",
     "📥 Return Book", "⏰ Overdue Books", "📊 Analytics"],
)

# ── helper to force reload after write operations ────────────
def reload_manager():
    """Clear cached manager so fresh CSV data is loaded."""
    get_manager.clear()
    st.rerun()

if page == "📖 View Books":
    st.header("📖 All Books")
    books = manager.get_all_books()
    if books.empty:
        st.info("No books in the catalogue yet. Add one from the sidebar!")
    else:
        st.dataframe(books, use_container_width=True, hide_index=True)

elif page == "➕ Add Book":
    st.header("➕ Add a New Book")
    with st.form("add_book_form"):
        title = st.text_input("Title")
        author = st.text_input("Author")
        category = st.selectbox("Category",
                                ["Fiction", "Dystopia", "Science", "Technology",
                                 "Philosophy", "History", "Other"])
        copies = st.number_input("Total Copies", min_value=1, value=1, step=1)
        submitted = st.form_submit_button("Add Book")

    if submitted:
        if not title or not author:
            st.warning("Please fill in both Title and Author.")
        else:
            book = manager.add_book(title, author, category, copies)
            st.success(f"Added: {book}")
            reload_manager()

elif page == "📗 Issue Book":
    st.header("📗 Issue a Book")
    books = manager.get_all_books()
    available = books[books["available_copies"] > 0]

    if available.empty:
        st.info("No books available for issuing right now.")
    else:
        with st.form("issue_form"):
            options = {f"{r['title']}  (ID {r['book_id']})": r["book_id"]
                       for _, r in available.iterrows()}
            choice = st.selectbox("Select Book", list(options.keys()))
            borrower = st.text_input("Borrower Name")
            submitted = st.form_submit_button("Issue")

        if submitted:
            if not borrower:
                st.warning("Enter borrower name.")
            else:
                try:
                    manager.issue_book(options[choice], borrower)
                    st.success(f"Issued *{choice}* to **{borrower}**")
                    reload_manager()
                except ValueError as e:
                    st.error(str(e))

elif page == "📥 Return Book":
    st.header("📥 Return a Book")
    active = manager.get_active_borrows()

    if active.empty:
        st.info("No books currently issued.")
    else:
        # show active borrows
        display = active.merge(
            manager.get_all_books()[["book_id", "title"]], on="book_id", how="left"
        )
        st.dataframe(display[["book_id", "title", "borrower", "issue_date", "due_date"]],
                      use_container_width=True, hide_index=True)

        with st.form("return_form"):
            options = {f"{r['title']} — {r['borrower']}  (ID {r['book_id']})":
                       (r["book_id"], r["borrower"])
                       for _, r in display.iterrows()}
            choice = st.selectbox("Select borrow to return", list(options.keys()))
            submitted = st.form_submit_button("Return")

        if submitted:
            bid, bname = options[choice]
            try:
                manager.return_book(bid, bname)
                st.success(f"Returned *{choice}*")
                reload_manager()
            except ValueError as e:
                st.error(str(e))

elif page == "⏰ Overdue Books":
    st.header("⏰ Overdue Books")
    overdue = manager.get_overdue_books()

    if overdue.empty:
        st.success("🎉 No overdue books!")
    else:
        display = overdue.merge(
            manager.get_all_books()[["book_id", "title"]], on="book_id", how="left"
        )
        cols = ["book_id", "title", "borrower", "issue_date", "due_date", "days_overdue"]
        st.dataframe(display[cols], use_container_width=True, hide_index=True)
        st.caption(f"Total overdue: {len(display)}")

elif page == "📊 Analytics":
    st.header("📊 Borrowing Analytics")
    analytics = Analytics(manager.books_df, manager.borrows_df)

    tab1, tab2, tab3 = st.tabs(
        ["Borrow Frequency", "Book Popularity", "Category Analysis"]
    )

    with tab1:
        st.subheader("Borrows per Month")
        fig = analytics.borrow_frequency_chart()
        st.pyplot(fig)

    with tab2:
        st.subheader("Most Popular Books")
        fig = analytics.book_popularity_chart()
        st.pyplot(fig)

    with tab3:
        st.subheader("Borrows by Category")
        fig = analytics.category_analysis_chart()
        st.pyplot(fig)
