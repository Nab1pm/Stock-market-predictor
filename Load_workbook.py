from openpyxl import load_workbook


file = "sp500_earnings.xlsx" 
wb = load_workbook(file, data_only= True)
ws = wb["Sheet"]

def getdataset():
    dataset = []

    for i in range(2, 3351):
        for ii in range (15,25):
            cell = ws.cell(i,ii)
            if not isinstance(cell.value, (int, float)): cell.value = ""; print (i , ii)
            dataset.append(cell.value)
    return(dataset)
#print(getdataset())

wb.save("sp500_earnings_cleaned.xlsx")
wb.close()
