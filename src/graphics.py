import pickle
import matplotlib.pyplot as plt
import json
import numpy 

    
def Graphics_x_func_in_x(_x, func_in_x):#построение графика x,y,f(x,y)
    x =[]
    y= []
    z = []
    x.append(_x[:, 0])
    y.append(_x[:, 1])
    z.append(func_in_x)
    x = numpy.array(x).reshape(-1, 1)
    y = numpy.array(y).reshape(-1, 1)
    z = numpy.array(z).reshape(-1, 1)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    n = int(x.shape[0] ** 0.5)
    ax.plot_surface(numpy.resize(x, (n,n)),
    numpy.resize(y,(n,n)),
    numpy.resize(z, (n,n)))
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Res')
    plt.show()
    plt.savefig('x_y_f(x,y)', format='png')


def Save_Graphic(name,data):
    with open(name, "wb") as f: 
        pickle.dump(data, f)

def Grathics_from_dict(dict,name, name_x, name_y, name_z): #построение графика по словарю 
    #использовали для исследования гиперпараметров
    x =[]
    y= []
    z = []
    for (key_x, key_y), value in dict.items():
        x.append(key_x)
        y.append(key_y)
        z.append(value)
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(x, y, z)
    ax.set_xlabel(name_x)
    ax.set_ylabel(name_y)
    ax.set_zlabel(name_z)
    plt.show()
    plt.savefig(name, format='png')

def Get_two_Graf_from_file(name1, name2, label1, label2, name_x, name_y):# использовали для двух графиков с удалением и без
    with open(name1, "rb") as fp:
        data1 = pickle.load(fp)
    with open(name2, "rb") as fp1:
        data2 = pickle.load(fp1)
    fig, axs = plt.subplots()
    axs.plot(range (len(data1)), data1, c = 'green',label = label1)
    axs.plot(range (len(data2)), data2, c = 'red', label = label2)
    axs.set_xlabel(name_x)
    axs.set_ylabel(name_y)
    axs.grid()
    axs.legend()
    plt.savefig('With_without_del.png', format='png')