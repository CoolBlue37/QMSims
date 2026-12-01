import cupy as cp
import math


def func1S(mass, e, x1, y1, z1):
    a_0 = 1/(mass*e**2)
    theta = cp.arctan2(y1, x1)
    phi = cp.arccos(z1 / (x1**2+y1**2+z1**2)**0.5)
    r = cp.sqrt((x1**2+y1**2+z1**2))
    
    #1S
    norm = 1/ (cp.pi * a_0**3) ** 0.5
    envelope = cp.exp(-r/a_0)
    angular = 1

    return norm * envelope * angular

def func2Py(mass, e, x1, y1, z1):
    a_0 = 1/(mass*e**2)
    theta = cp.arctan2(y1, x1)
    phi = cp.arccos(z1 / (x1**2+y1**2+z1**2)**0.5)
    r = cp.sqrt((x1**2+y1**2+z1**2))
    
    #2Py
    norm = 1/(4*math.sqrt(2*math.pi*a_0**5))
    envelope = r * cp.exp(-r/(2*a_0))
    angular = cp.sin(theta) * cp.sin(phi)

    return norm * envelope * angular

def func3Py(mass, e, x1, y1, z1):
    a_0 = 1/(mass*e**2)
    theta = cp.arctan2(y1, x1)
    phi = cp.arccos(z1 / (x1**2+y1**2+z1**2)**0.5)
    r = cp.sqrt((x1**2+y1**2+z1**2))

    #3Py
    norm = math.sqrt(2) / (81*math.sqrt(math.pi*a_0**5))
    envelope = (6-r/a_0) * r * cp.exp(-r/(3*a_0))
    angular = cp.sin(theta) * cp.sin(phi)

    return norm * envelope * angular

def func2S(mass, e, x1, y1, z1):
    a_0 = 1/(mass*e**2)
    r = cp.sqrt((x1**2+y1**2+z1**2))

    #2S
    norm = 1/ (4*math.sqrt(2*math.pi*(a_0**3)))
    envelope = (2 - r/a_0) *  cp.exp(-r/(2*a_0))

    return norm * envelope


def func3S(mass, e, x1, y1, z1):
    a_0 = 1/(mass*e**2)
    r = cp.sqrt((x1**2+y1**2+z1**2))

    #2S
    norm = 1/ (81*math.sqrt(3*math.pi*a_0**5))
    envelope = (6 - r/a_0 + 2* r**2 / (9 * a_0**2)) *  cp.exp(-r/(3*a_0))

    return norm * envelope


def func3Dy2(mass, e, x1, y1, z1):
    a_0 = 1/(mass*e**2)
    theta = cp.arctan2(y1, x1)
    phi = cp.arccos(z1 / (x1**2+y1**2+z1**2)**0.5)
    r = cp.sqrt((x1**2+y1**2+z1**2))

    #3Py
    norm = math.sqrt(5) / (4*81*math.sqrt(6*math.pi*a_0**7))
    envelope = r**2 * cp.exp(-r/(3*a_0))
    angular = (2 * y1**2 - x1**2 - z1**2) / r**2

    return norm * envelope * angular
