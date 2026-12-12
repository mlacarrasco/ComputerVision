import numpy as np
import matplotlib.pyplot as plt

p1 = np.array([1,1])
p2 = np.array([2,1])
p3 = np.array([2,2])
p4 = np.array([1,2])


plt.figure()
plt.scatter(p1[0],p1[1])
plt.scatter(p2[0],p2[1])
plt.scatter(p3[0],p3[1])
plt.scatter(p4[0],p4[1])
plt.show()

theta = np.deg2rad(45)
tx = 5
ty =15
R = np.array([[np.cos(theta), np.sin(theta)],
               [-np.sin(theta), np.cos(theta)]])

delta = np.array([[tx],
                  [ty]])
t = -R@delta
print(t)
t1= t[0][0]
t2= t[1][0]

print(theta)
np.array([[ np.cos(theta), np.sin(theta), t1],
          [-np.sin(theta), np.cos(theta), t2],
          [0,               0,            1]])
