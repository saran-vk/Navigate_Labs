import os
import pandas as pd
from datetime import datetime, timedelta
from models.book import Book


BOOKS_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "books.csv")
BORROW_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "borrow_log.csv")

BOOK_COLUMNS = ["book_id", "title", "author", "category", "total_copies", "available_copies"]
BORROW_COLUMNS = ["book_id", "borrower", "issue_date", "due_date", "return_date"]


class LibraryManager:

    def __init__(self):
        self.books_df = self._load_books()
        self.borrows_df = self._load_borrows()

    def _load_books(self) -> pd.DataFrame:
        if os.path.exists(BOOKS_CSV):
            df = pd.read_csv(BOOKS_CSV)
        else:
            df = pd.DataFrame(columns=BOOK_COLUMNS)
        return df

    def _load_borrows(self) -> pd.DataFrame:
        if os.path.exists(BORROW_CSV):
            df = pd.read_csv(BORROW_CSV)
            for col in ["issue_date", "due_date", "return_date"]:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            df = pd.DataFrame(columns=BORROW_COLUMNS)
        return df

    def _save_books(self):
        self.books_df.to_csv(BOOKS_CSV, index=False)

    def _save_borrows(self):
        self.borrows_df.to_csv(BORROW_CSV, index=False)

    def get_all_books(self) -> pd.DataFrame:
        return self.books_df.copy()

    def add_book(self, title: str, author: str, category: str, total_copies: int = 1):
        """Add a new book to the catalogue."""
        new_id = int(self.books_df["book_id"].max() + 1) if len(self.books_df) else 1
        book = Book(new_id, title, author, category, total_copies)
        self.books_df = pd.concat(
            [self.books_df, pd.DataFrame([book.to_dict()])], ignore_index=True
        )
        self._save_books()
        return book

    def issue_book(self, book_id: int, borrower: str, loan_days: int = 14):
        """Issue a book to a borrower."""
        mask = self.books_df["book_id"] == book_id
        if not mask.any():
            raise ValueError("Book not found.")
        row = self.books_df.loc[mask].iloc[0]
        if row["available_copies"] <= 0:
            raise ValueError("No copies available.")

        # decrease available copies
        self.books_df.loc[mask, "available_copies"] -= 1
        self._save_books()

        # log the borrow
        today = datetime.now()
        record = {
            "book_id": book_id,
            "borrower": borrower,
            "issue_date": today,
            "due_date": today + timedelta(days=loan_days),
            "return_date": pd.NaT,
        }
        self.borrows_df = pd.concat(
            [self.borrows_df, pd.DataFrame([record])], ignore_index=True
        )
        self._save_borrows()

    def return_book(self, book_id: int, borrower: str):
        """Mark the earliest open borrow for this book+borrower as returned."""
        mask = (
            (self.borrows_df["book_id"] == book_id)
            & (self.borrows_df["borrower"] == borrower)
            & (self.borrows_df["return_date"].isna())
        )
        if not mask.any():
            raise ValueError("No active borrow found for this book and borrower.")

        idx = self.borrows_df.loc[mask].index[0]
        self.borrows_df.at[idx, "return_date"] = datetime.now()
        self._save_borrows()

        # increase available copies
        book_mask = self.books_df["book_id"] == book_id
        self.books_df.loc[book_mask, "available_copies"] += 1
        self._save_books()

    def get_overdue_books(self) -> pd.DataFrame:
        """Return borrows that are past due and not yet returned."""
        now = datetime.now()
        mask = (self.borrows_df["return_date"].isna()) & (self.borrows_df["due_date"] < now)
        overdue = self.borrows_df.loc[mask].copy()
        if not overdue.empty:
            overdue["days_overdue"] = (now - overdue["due_date"]).dt.days
        return overdue

    def get_active_borrows(self) -> pd.DataFrame:
        """Return all borrows that have not been returned yet."""
        return self.borrows_df[self.borrows_df["return_date"].isna()].copy()
