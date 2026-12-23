# title: Grover search
# about: Find one marked item among 256, with a histogram of the measurements.
import matplotlib.pyplot as plt
from Qsun.Qapplication.Qalgorithm import grover_search

marked = '10110011'
states, counts, success = grover_search(8, [marked])
print('most frequent result:', states[counts.argmax()])
print('success probability: ', round(float(success), 5))

plt.figure(figsize=(6, 3))
plt.bar([int(s, 2) for s in states], counts, width=3, color='#e07a10')
plt.xlim(0, 255)
plt.xlabel('basis state')
plt.ylabel('counts')
plt.show()
