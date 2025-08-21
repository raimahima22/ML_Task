from fpdf import FPDF

pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=12)
pdf.cell(200, 10, txt="This is a test PDF for FastAPI ingestion.", ln=True, align="L")

pdf.output("C:/Users/Acer/Desktop/ml_task/doc.pdf")
print("PDF created successfully!")
