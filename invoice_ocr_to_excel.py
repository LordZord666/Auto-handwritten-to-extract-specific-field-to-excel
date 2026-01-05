import os
import re
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import easyocr
import pandas as pd
import pytesseract
from difflib import SequenceMatcher

# ================= CONFIG =================
INPUT_FOLDER = "input_images"
PROBLEMED_FOLDER = "problemed_images"
OUTPUT_FOLDER = "output_excel"
OUTPUT_FILE = "Lab_Invoices.xlsx"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(PROBLEMED_FOLDER, exist_ok=True)
OUTPUT_PATH = os.path.join(OUTPUT_FOLDER, OUTPUT_FILE)

# Initialize EasyOCR reader
easyocr_reader = easyocr.Reader(['en'], gpu=False)

# =========================================

# More comprehensive test name mapping
TEST_FIX_MAP = {
    "ana": "ANA (IF)",
    "ana if": "ANA (IF)",
    "anaif": "ANA (IF)",
    "ana (if)": "ANA (IF)",
    "tacrolimus": "Tacrolimus",
    "cbc": "CBC; Complete Blood Count",
    "rft": "RFT; Renal Function Test",
    "lft": "LFT; Liver Function Test",
    "crp": "CRP; C-Reactive Protein Quantitative",
    "rbs": "Random Blood Sugar",
    "tsh": "TSH",
    "urine r/e": "Urine Routine Examination",
    "urine rie": "Urine Routine Examination",
    "vitamin d": "Vitamin D",
}

def extract_bill_number_from_text(text):
    """Try multiple methods to extract bill number from text"""
    # Method 1: Look for patterns like "No: 123" or "Bill No: 123"
    patterns = [
        r'No[:\s\.]+(\d{3,6})',
        r'Bill[:\s\.]+(\d{3,6})',
        r'Invoice[:\s\.]+(\d{3,6})',
        r'\b(\d{3,6})\s*$',
        r'No\.?\s*(\d+)',
    ]
    
    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for match in matches:
                if 3 <= len(match) <= 6:  # Bill numbers are usually 3-6 digits
                    return match
    
    # Method 2: Look for any 3-6 digit number in certain positions
    lines = text.split('\n')
    for i, line in enumerate(lines):
        # Look at first few lines where bill number is likely to be
        if i < 5:
            numbers = re.findall(r'\b(\d{3,6})\b', line)
            if numbers:
                return numbers[0]
    
    # Method 3: Extract all numbers and try to find the most likely bill number
    all_numbers = re.findall(r'\b(\d{3,6})\b', text)
    if all_numbers:
        # Return the first number that's not likely a year or age
        for num in all_numbers:
            if len(num) == 4 and num.startswith('20'):  # Skip years like 2025
                continue
            if len(num) == 2 and int(num) < 100:  # Skip ages
                continue
            return num
    
    return ""

def aggressive_preprocessing(image_path):
    """Extremely aggressive preprocessing for very poor quality images"""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Make a copy for different processing techniques
    results = {}
    
    # TECHNIQUE 1: Extreme contrast and sharpening
    img1 = img.copy()
    
    # Convert to grayscale for initial processing
    gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    
    # Extreme contrast using histogram equalization
    gray_eq = cv2.equalizeHist(gray)
    
    # Apply adaptive thresholding
    binary = cv2.adaptiveThreshold(gray_eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 11, 2)
    
    # Invert if needed (white text on black background)
    white_pixels = np.sum(binary == 255)
    black_pixels = np.sum(binary == 0)
    if black_pixels > white_pixels * 2:
        binary = cv2.bitwise_not(binary)
    
    results['binary'] = binary
    
    # TECHNIQUE 2: CLAHE with extreme parameters
    img2 = img.copy()
    lab = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced_lab = cv2.merge((cl, a, b))
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    results['clahe'] = enhanced_bgr
    
    # TECHNIQUE 3: Color isolation (try to remove background)
    img3 = img.copy()
    # Convert to HSV
    hsv = cv2.cvtColor(img3, cv2.COLOR_BGR2HSV)
    # Create mask for dark colors (text is usually dark)
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 255, 100])
    mask = cv2.inRange(hsv, lower_dark, upper_dark)
    # Apply mask
    result = cv2.bitwise_and(img3, img3, mask=mask)
    results['color_isolated'] = result
    
    # TECHNIQUE 4: Denoising and sharpening
    img4 = img.copy()
    # Denoise
    denoised = cv2.fastNlMeansDenoisingColored(img4, None, 30, 30, 7, 21)
    # Sharpen
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(denoised, -1, kernel)
    results['denoised_sharp'] = sharpened
    
    # TECHNIQUE 5: PIL-based enhancement
    pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    
    # Extreme contrast
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img_contrast = enhancer.enhance(3.0)
    
    # Extreme sharpness
    enhancer = ImageEnhance.Sharpness(pil_img_contrast)
    pil_img_sharp = enhancer.enhance(5.0)
    
    # Convert to numpy
    pil_enhanced = cv2.cvtColor(np.array(pil_img_sharp), cv2.COLOR_RGB2BGR)
    results['pil_enhanced'] = pil_enhanced
    
    # TECHNIQUE 6: Edge detection based
    img6 = img.copy()
    gray6 = cv2.cvtColor(img6, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray6, 50, 150)
    # Dilate edges to make text more connected
    kernel = np.ones((2,2), np.uint8)
    dilated_edges = cv2.dilate(edges, kernel, iterations=1)
    results['edges'] = dilated_edges
    
    return results

def extract_text_all_methods(image_path):
    """Try every possible OCR method and return all text"""
    all_results = []
    
    # Get preprocessed images
    processed = aggressive_preprocessing(image_path)
    if processed is None:
        return []
    
    # Try EasyOCR on all processed versions
    for method_name, img in processed.items():
        try:
            # Convert to 3-channel if needed
            if len(img.shape) == 2:
                img_3channel = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            else:
                img_3channel = img
            
            # Try EasyOCR with different parameters
            for text_threshold in [0.3, 0.5, 0.7]:
                try:
                    result = easyocr_reader.readtext(
                        img_3channel, 
                        paragraph=True,
                        text_threshold=text_threshold,
                        link_threshold=text_threshold
                    )
                    text = "\n".join([item[1] for item in result])
                    if text.strip() and len(text.strip()) > 20:
                        all_results.append((f"EasyOCR_{method_name}_th{text_threshold}", text))
                except:
                    pass
        except Exception as e:
            print(f"  EasyOCR {method_name} failed: {e}")
    
    # Also try with the original image
    try:
        original_img = cv2.imread(image_path)
        if original_img is not None:
            result = easyocr_reader.readtext(original_img, paragraph=True)
            text = "\n".join([item[1] for item in result])
            if text.strip():
                all_results.append(("EasyOCR_original", text))
    except:
        pass
    
    # Try Tesseract on best looking images
    try:
        # Use the clahe enhanced image for Tesseract
        if 'clahe' in processed:
            temp_path = "temp_tesseract.png"
            cv2.imwrite(temp_path, processed['clahe'])
            
            # Try different page segmentation modes
            for psm in [3, 4, 6, 11]:
                try:
                    text = pytesseract.image_to_string(temp_path, config=f'--psm {psm} --oem 3')
                    if text.strip():
                        all_results.append((f"Tesseract_psm{psm}", text))
                except:
                    pass
            
            # Also try with custom config
            try:
                text = pytesseract.image_to_string(temp_path, config='--psm 6 --oem 3 -c tessedit_char_whitelist=0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:, ')
                if text.strip():
                    all_results.append(("Tesseract_whitelist", text))
            except:
                pass
    
    except Exception as e:
        print(f"  Tesseract failed: {e}")
    
    return all_results

def find_best_ocr_result(ocr_results):
    """Find the best OCR result from multiple attempts"""
    if not ocr_results:
        return "", []
    
    # Filter out results with mostly garbage
    valid_results = []
    for method, text in ocr_results:
        # Count meaningful characters
        meaningful = sum(1 for c in text if c.isalnum() or c in ' .,:-')
        ratio = meaningful / len(text) if len(text) > 0 else 0
        
        if ratio > 0.3 and len(text) > 30:  # At least 30% meaningful and 30 chars
            valid_results.append((method, text, len(text), ratio))
    
    if not valid_results:
        # Return the longest text even if low quality
        ocr_results.sort(key=lambda x: len(x[1]), reverse=True)
        return ocr_results[0][1], ocr_results
    
    # Sort by length * quality ratio
    valid_results.sort(key=lambda x: x[2] * x[3], reverse=True)
    
    best_method, best_text, length, ratio = valid_results[0]
    print(f"  Selected: {best_method}, length: {length}, quality: {ratio:.2f}")
    
    # Combine with other good results
    combined_text = best_text
    for method, text, length, ratio in valid_results[1:4]:  # Take next 3 best
        if ratio > 0.4:
            # Add unique lines
            for line in text.split('\n'):
                line = line.strip()
                if line and line not in combined_text:
                    combined_text += '\n' + line
    
    return combined_text, ocr_results

def extract_information_manual(image_path):
    """Manual extraction by looking for specific patterns in the image"""
    img = cv2.imread(image_path)
    if img is None:
        return {}
    
    # Try to extract using template matching or ROI detection
    # This is a fallback when OCR fails completely
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply threshold
    _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    
    # Find contours (potential text regions)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by y-position (top to bottom)
    contours = sorted(contours, key=lambda c: cv2.boundingRect(c)[1])
    
    extracted_data = {}
    roi_texts = []
    
    # Extract ROI and try OCR on each
    for i, contour in enumerate(contours[:10]):  # Only first 10 contours
        x, y, w, h = cv2.boundingRect(contour)
        if w > 50 and h > 20:  # Filter small noise
            roi = img[y:y+h, x:x+w]
            
            # Try OCR on this ROI
            try:
                result = easyocr_reader.readtext(roi, paragraph=True)
                text = " ".join([item[1] for item in result])
                if text.strip():
                    roi_texts.append(text)
                    print(f"  ROI {i}: {text[:50]}...")
            except:
                pass
    
    # Try to find patterns in ROI texts
    combined_roi_text = " ".join(roi_texts)
    
    # Look for bill number
    bill_no = extract_bill_number_from_text(combined_roi_text)
    if bill_no:
        extracted_data['Bill No.'] = bill_no
    
    return extracted_data

def process_image(image_path):
    """Main processing function for a single image"""
    print(f"\nProcessing: {os.path.basename(image_path)}")
    
    # Try multiple OCR methods
    print("  Running OCR with multiple methods...")
    ocr_results = extract_text_all_methods(image_path)
    
    if not ocr_results:
        print("  All OCR methods failed completely")
        # Try manual extraction as last resort
        manual_data = extract_information_manual(image_path)
        return manual_data, []
    
    # Get best text
    best_text, all_results = find_best_ocr_result(ocr_results)
    
    if not best_text.strip():
        print("  No valid text extracted")
        manual_data = extract_information_manual(image_path)
        return manual_data, all_results
    
    print(f"  Extracted {len(best_text)} characters")
    
    # Try to extract bill number
    bill_no = extract_bill_number_from_text(best_text)
    
    # Extract other information
    extracted_data = extract_all_fields(best_text)
    
    if bill_no and not extracted_data.get('Bill No.'):
        extracted_data['Bill No.'] = bill_no
        extracted_data['Serial No'] = int(bill_no[:6]) if bill_no and bill_no.isdigit() else 0
    
    return extracted_data, all_results

def extract_all_fields(text):
    """Extract all possible fields from text"""
    data = {
        "Serial No": None,
        "Invoice Partner Display Name": "",
        "Bill No.": "",
        "Invoice/Bill Date": "",
        "Age": "",
        "Gender": "",
        "Ref. Doctor Name": "",
        "Discount": "",
        "Grand Total": "",
        "Raw Text": text
    }
    
    # Try to find patient name
    name_patterns = [
        r"Name[:\s\.]+([A-Za-z\s\.]+?)(?:\n|Age|Sex|Gender|$)",
        r"Patient['s]*\s*Name[:\s\.]+([A-Za-z\s\.]+)",
        r"Name\s+([A-Za-z\s\.]+)\s+Age",
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data["Invoice Partner Display Name"] = match.group(1).strip()
            break
    
    # Age and Gender
    age_gender_patterns = [
        r"Age[:\s\.]*(\d+)[/\s]*([MFmf])",
        r"Age[/\s]*Sex[:\s\.]*(\d+)[/\s]*([MFmf])",
        r"Sex[:\s\.]*([MFmf])[/\s]*Age[:\s\.]*(\d+)",
    ]
    
    for pattern in age_gender_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            if match.group(1).isdigit():
                data["Age"] = match.group(1)
                data["Gender"] = "Male" if match.group(2).upper() == "M" else "Female"
            else:
                data["Age"] = match.group(2)
                data["Gender"] = "Male" if match.group(1).upper() == "M" else "Female"
            break
    
    # Date
    date_patterns = [
        r"Date[:\s\.]*(\d{1,2})[\./\-](\d{1,2}|[A-Za-z]+)[\./\-](\d{2,4})",
        r"(\d{1,2})[\./\-](\d{1,2}|[A-Za-z]+)[\./\-](\d{2,4})",
    ]
    
    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            for day, month, year in matches:
                if len(year) == 2:
                    year = '20' + year
                try:
                    if month.isalpha():
                        month_name = month[:3].capitalize()
                        month_map = {'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04', 
                                    'May': '05', 'Jun': '06', 'Jul': '07', 'Aug': '08',
                                    'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'}
                        month_num = month_map.get(month_name, '01')
                    else:
                        month_num = month.zfill(2)
                    
                    data["Invoice/Bill Date"] = f"{year}-{month_num}-{day.zfill(2)}"
                    break
                except:
                    continue
    
    # Doctor name
    doctor_patterns = [
        r"Dr\.\s+([A-Za-z\s\.]+)",
        r"Doctor[:\s\.]+([A-Za-z\s\.]+)",
        r"Ref\.\s+Dr\.\s+([A-Za-z\s\.]+)",
    ]
    
    for pattern in doctor_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data["Ref. Doctor Name"] = match.group(1).strip()
            break
    
    # Amounts
    amount_patterns = [
        r"Total[:\s\.]*(\d+)",
        r"Grand\s+Total[:\s\.]*(\d+)",
        r"Amount[:\s\.]*(\d+)",
    ]
    
    for pattern in amount_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            data["Grand Total"] = match.group(1)
            break
    
    # Discount
    discount_match = re.search(r"Discount[:\s\.]*(\d+)", text, re.IGNORECASE)
    if discount_match:
        data["Discount"] = discount_match.group(1)
    
    return data

def extract_tests(text):
    """Extract test names and amounts"""
    tests = []
    
    # Look for patterns like "1. Test Name 1800" or "Test Name Rs. 1800"
    patterns = [
        r'(\d+)[\.\)]\s*([A-Za-z0-9\s\(\)\/\-&]+?)\s+(\d{3,4})',
        r'([A-Za-z0-9\s\(\)\/\-&]+?)\s+Rs?\.?\s*(\d{3,4})',
        r'([A-Za-z0-9\s\(\)\/\-&]+?)\s+(\d{3,4})\s*$',
    ]
    
    lines = text.split('\n')
    for line in lines:
        line = line.strip()
        if len(line) < 5:
            continue
        
        for pattern in patterns:
            matches = re.findall(pattern, line, re.IGNORECASE)
            for match in matches:
                if len(match) == 3:
                    test_name = match[1].strip()
                    amount = match[2]
                else:
                    test_name = match[0].strip()
                    amount = match[1]
                
                # Filter out non-tests
                if test_name.lower() in ['total', 'discount', 'amount', 'subtotal', 'grand total']:
                    continue
                if len(test_name) < 2:
                    continue
                
                # Normalize test name
                normalized = TEST_FIX_MAP.get(test_name.lower(), test_name)
                tests.append((normalized, amount))
                break  # Only take first match per line
    
    # If no tests found, look for ANA specifically (from your example)
    if not tests and 'ana' in text.lower():
        # Try to find amount near ANA
        ana_pattern = r'ANA.*?(\d{3,4})'
        match = re.search(ana_pattern, text, re.IGNORECASE)
        if match:
            tests.append(("ANA (IF)", match.group(1)))
    
    return tests

# ================= MAIN PROCESSING =================
def main():
    # Load existing data
    existing_bill_nos = set()
    existing_rows = []
    if os.path.exists(OUTPUT_PATH):
        try:
            df_existing = pd.read_excel(OUTPUT_PATH, sheet_name="Invoices", dtype=str)
            existing_rows = df_existing.to_dict("records")
            existing_bill_nos = set(df_existing["Bill No."].dropna().astype(str))
        except:
            pass
    
    new_invoices = []
    problematic_images = []
    
    # Process both folders
    folders = [INPUT_FOLDER, PROBLEMED_FOLDER]
    
    for folder in folders:
        if not os.path.exists(folder):
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing folder: {folder}")
        print('='*60)
        
        image_files = [f for f in sorted(os.listdir(folder)) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        for filename in image_files:
            image_path = os.path.join(folder, filename)
            
            # Process the image
            extracted_data, ocr_results = process_image(image_path)
            
            # Check if we got a bill number
            bill_no = extracted_data.get('Bill No.', '')
            
            if not bill_no:
                print(f"  ❌ No bill number found for {filename}")
                problematic_images.append({
                    "Filename": filename,
                    "Folder": folder,
                    "Reason": "No bill number detected",
                    "OCR Methods Tried": len(ocr_results),
                    "Best Text Preview": extracted_data.get('Raw Text', '')[:100] + "..." if extracted_data.get('Raw Text') else "No text"
                })
                continue
            
            # Check if already processed
            if bill_no in existing_bill_nos:
                print(f"  ⚠ Already processed: Bill No. {bill_no}")
                continue
            
            print(f"  ✅ Found Bill No.: {bill_no}")
            
            # Extract tests from the best text
            tests = extract_tests(extracted_data.get('Raw Text', ''))
            
            if not tests:
                print(f"  ⚠ No tests detected for Bill No. {bill_no}")
                tests = [("No Test Detected", "")]
            
            print(f"  Found {len(tests)} test(s)")
            
            # Add to new invoices
            new_invoices.append({
                "header": extracted_data,
                "tests": tests,
                "filename": filename
            })
    
    # Save to Excel
    print(f"\n{'='*60}")
    print("Saving results...")
    print('='*60)
    
    new_rows = []
    for inv in new_invoices:
        header = inv["header"]
        tests = inv["tests"]
        
        # Determine status
        raw_text = header.get('Raw Text', '').lower()
        status = "Cancelled" if any(word in raw_text for word in ['cancel', 'cancelled', 'void']) else "pending"
        
        num_tests = len(tests)
        for i, (test_name, amount) in enumerate(tests):
            total_amount = header.get("Grand Total", "") if i == num_tests - 1 else ""
            
            row = {
                "Invoice Partner Display Name": header.get("Invoice Partner Display Name", "") if i == 0 else "",
                "Bill No.": header.get("Bill No.", "") if i == 0 else "",
                "Invoice/Bill Date": header.get("Invoice/Bill Date", "") if i == 0 else "",
                "Age": header.get("Age", "") if i == 0 else "",
                "Gender": header.get("Gender", "") if i == 0 else "",
                "Ref. Doctor Name": header.get("Ref. Doctor Name", "") if i == 0 else "",
                "Invoice Lines/Product": test_name,
                "Invoice lines/Discount Amount": header.get("Discount", "") if i == 0 else "",
                "status": status if i == 0 else "",
                "amount": amount,
                "Total Amount": total_amount,
                "Source File": header.get("Source File", inv["filename"]) if i == 0 else ""
            }
            new_rows.append(row)
    
    # Create DataFrame and save
    columns_order = [
        "Invoice Partner Display Name", "Bill No.", "Invoice/Bill Date", 
        "Age", "Gender", "Ref. Doctor Name", "Invoice Lines/Product",
        "Invoice lines/Discount Amount", "status", "amount", "Total Amount",
        "Source File"
    ]
    
    with pd.ExcelWriter(OUTPUT_PATH, engine='openpyxl') as writer:
        if existing_rows or new_rows:
            all_rows = existing_rows + new_rows
            df_invoices = pd.DataFrame(all_rows)
            # Ensure all columns exist
            for col in columns_order:
                if col not in df_invoices.columns:
                    df_invoices[col] = ""
            df_invoices = df_invoices[columns_order]
        else:
            df_invoices = pd.DataFrame(columns=columns_order)
        
        df_invoices.to_excel(writer, sheet_name="Invoices", index=False)
        
        # Save problematic images info
        if problematic_images:
            df_problems = pd.DataFrame(problematic_images)
            df_problems.to_excel(writer, sheet_name="Problematic Images", index=False)
        
        # Save OCR debug info
        if new_invoices:
            debug_data = []
            for inv in new_invoices:
                debug_data.append({
                    "Bill No.": inv["header"].get("Bill No.", ""),
                    "Filename": inv["filename"],
                    "Name": inv["header"].get("Invoice Partner Display Name", ""),
                    "Tests Found": len(inv["tests"]),
                    "Text Length": len(inv["header"].get("Raw Text", ""))
                })
            df_debug = pd.DataFrame(debug_data)
            df_debug.to_excel(writer, sheet_name="OCR Debug", index=False)
    
    print(f"\n✅ Excel file created: {OUTPUT_PATH}")
    print(f"✅ New invoices added: {len(new_invoices)}")
    print(f"⚠ Problematic images: {len(problematic_images)}")
    
    if problematic_images:
        print("\nProblematic images details:")
        for item in problematic_images[:5]:  # Show first 5
            print(f"  - {item['Filename']}: {item['Reason']}")
        if len(problematic_images) > 5:
            print(f"  ... and {len(problematic_images) - 5} more")
    
    print("\n🎉 Processing complete!")

if __name__ == "__main__":
    main()