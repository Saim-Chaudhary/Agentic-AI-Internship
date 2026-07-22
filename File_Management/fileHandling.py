def process(line):
    # Remove whitespace and newlines
    clean_line = line.strip()  
    print(clean_line)


with open("example.txt", "r") as file:
    for line in file:
        process(line)


