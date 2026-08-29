import os
import pypdf

class PDFProcessingError(Exception):
    """Custom exception raised during PDF validation or text extraction."""
    pass

class PDFProcessor:
    """Service to validate uploaded PDF files and extract readable text."""

    MAX_FILE_SIZE_BYTES = 16 * 1024 * 1024  # 16 MB limit

    @classmethod
    def validate_and_extract(cls, file_path: str) -> dict:
        """
        Validates the PDF file and extracts clean text.

        :param file_path: Absolute or relative path to the uploaded PDF file.
        :return: Dictionary containing 'text', 'num_pages', and 'char_count'.
        :raises PDFProcessingError: If validation or extraction fails.
        """
        if not os.path.exists(file_path):
            raise PDFProcessingError("Uploaded file path does not exist.")

        # Check file extension
        if not file_path.lower().endswith(".pdf"):
            raise PDFProcessingError("Invalid file extension. Please upload a valid .pdf document.")

        # Check file size
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise PDFProcessingError("The uploaded PDF file is empty (0 bytes).")
        
        if file_size > cls.MAX_FILE_SIZE_BYTES:
            raise PDFProcessingError(f"File size exceeds the 16MB maximum limit.")

        # Extract text page by page
        try:
            reader = pypdf.PdfReader(file_path)
            num_pages = len(reader.pages)

            if num_pages == 0:
                raise PDFProcessingError("The PDF document has 0 pages.")

            extracted_text_chunks = []
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    extracted_text_chunks.append(page_text.strip())

            full_text = "\n\n".join(extracted_text_chunks).strip()

            if not full_text or len(full_text) < 30:
                raise PDFProcessingError(
                    "No readable text could be extracted from this PDF. "
                    "Please ensure the document contains searchable text (not scanned image-only pages)."
                )

            return {
                "text": full_text,
                "num_pages": num_pages,
                "char_count": len(full_text),
                "word_count": len(full_text.split())
            }

        except pypdf.errors.PdfReadError as e:
            raise PDFProcessingError(f"Corrupted or invalid PDF format: {str(e)}")
        except PDFProcessingError:
            raise
        except Exception as e:
            raise PDFProcessingError(f"Failed to process PDF document: {str(e)}")
