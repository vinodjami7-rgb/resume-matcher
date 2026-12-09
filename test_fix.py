from app import find_skills

print(find_skills("Candidates should go the extra mile and excel in a fast-paced team"))
# expected: set()  (nothing)

print(find_skills("Experience with Go, R and Excel is a plus"))
# expected: {'go', 'r', 'excel'}

print(find_skills("Worked in R&D on Python tools"))
# expected: {'python'}