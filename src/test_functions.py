#вычисление двумерной функции в точке
from numpy import cos
from numpy import sin
from numpy import pi
from numpy import e as exp
from numpy import sqrt

#унимодальная функция 1
def objective(params, x): #0.48 0.26 r_min, r_max = -10.0, 10.0
    param1, param2 = params
    return param1 * (x[0]**2 + x[1]**2) - param2 * x[0] * x[1]

#r_min, r_max = -10, 10 1 1
def izom(params,x):
    param1, param2 = params
    return -cos(x[0]) * cos(x[1]) * exp(param2*(-((x[0] - pi)**2) + param1 * (x[1] - pi)**2))

def Ecli(params,x): #-20.0 -0.2 20 r_min, r_max = -5.0, 5.0
    param1, param2, param3 = params
    return param1 * exp(param2 * sqrt(0.5 * (x[0]**2 + x[1]**2))) - exp(0.5 * (cos(2 * pi * x[0]) + cos(2 * pi * x[1]))) + exp + param3

def Himmel(params, x):#-11 -7 r_min, r_max = -5.0, 5.0
    param1, param2 = params
    return (x[0]**2 + x[1] - param1)**2 + (x[0] + x[1]**2 -param2)**2

def Rastr(params, x): #10 r_min, r_max =-5.12 5.12
    param1 = params
    return param1*2 + (x[0]**2 - param1*cos(2*pi*x[0])) + (x[1]**2 - param1*cos(2*pi*x[1]))

def Sphere(params, x): #1 
    param1 = params
    return param1 * (x[0] + x[1])

def Rozenbr(params, x):#100 1
    param1, param2 = params
    return param1*(x[1] - x[0]**2)**2 + (x[0] - param2)**2

def Butt(params, x):#-7 -2 r_min, r_max = -10.0, 10.0
    param1, param2 = params
    return (x[0] + 2*x[1] + param1)**2 + (2*x[0] + x[1] + param2)**2

def Matias(params, x): #0.26 0.48 r_min, r_max = -10.0, 10.0
    param1, param2 = params
    return param1*(x[0]**2 + x[1]**2) - param2*x[0]*x[1]

def Eggholder(params, x):#47 r_min, r_max = -512, 512
    param1 = params
    return -(x[1] + param1)*sin(sqrt(abs(x[0]/2 + (x[1]+ param1)))) - x[0]*sin(sqrt(abs(x[0] - (x[1]+ param1))))

def Stab_Tanga(params, x):#r_min, r_max = -5, 5
    param1, param2, param3 = params
    return (x[0]**4 - 16*(x[0]**2)* param1 + 5*x[0]*param2 + x[1]**4 - 16*(x[1]**2)* param1 + 5*x[1]*param2) * param3 /2

def Shaffer2(params, x):#0.5 1 0.001 r_min, r_max = -100, 100
    param1, param2, param3 = params
    return param1 + ((sin(x[0]**2 + x[1]**2))**2 - param1)/(param2 + param3*(x[0]**2 + x[1]**2)) 
