class Book:
    """Represents a single book in the library."""

    def __init__(self, book_id: int, title: str, author: str, category: str,
                 total_copies: int = 1, available_copies: int = None):
        self.book_id = book_id
        self.title = title
        self.author = author
        self.category = category
        self.total_copies = total_copies
        self.available_copies = available_copies if available_copies is not None else total_copies

    def to_dict(self) -> dict:
        """Convert book to a dictionary (for DataFrame rows)."""
        return {
            "book_id": self.book_id,
            "title": self.title,
            "author": self.author,
            "category": self.category,
            "total_copies": self.total_copies,
            "available_copies": self.available_copies,
        }

    def is_available(self) -> bool:
        """Check if at least one copy is available for borrowing."""
        return self.available_copies > 0

    def issue(self):
        """Decrease available copies by 1."""
        if not self.is_available():
            raise ValueError(f"No copies available for '{self.title}'")
        self.available_copies -= 1

    def return_copy(self):
        """Increase available copies by 1."""
        if self.available_copies >= self.total_copies:
            raise ValueError(f"All copies already returned for '{self.title}'")
        self.available_copies += 1

    def __repr__(self):
        return (f"Book(id={self.book_id}, title='{self.title}', "
                f"author='{self.author}', available={self.available_copies}/{self.total_copies})")
