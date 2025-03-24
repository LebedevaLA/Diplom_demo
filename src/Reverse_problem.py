import numpy
from numpy import inf
from numpy import sqrt
from numpy import delete


class Reverse_problem:
    def __init__(self, x, params, eps, step, need_calc, func, delt): 
        self.__x = numpy.copy(x) # вектор точек
        self.copy_x= numpy.copy(x)# копия вектора точек
        self.func = func #рассматримаевая функция 
        self.calc_func_in_x = [] #значение функции в точке эталон
        self.__params = params #параметры
        self.ep = eps #минимальный вклад в ошибку
        self.step = step #шаг
        self.iter = 0 #количество итераций
        self.raspred = 0 #параметр для распределения
        self.min_point_c = 200 #какой-то параметр для формулы минимального количества точек после удаления
        self.curr_dim = self.__x.shape[0] #текущая размерность
        self.vector_ras = [0 for i in range(self.__x.shape[0])] # отклонение для вектора
        self.rec_point_count = max(len(params)*self.__x.shape[1],self.min_point_c) #минимальное количество точек после удаления
        self.sum_fi = [0 for i in range(self.__x.shape[0])] #накопительное отклонение
        self.max_func = -1000000000 #максимум функции при эталонных параметрах
        self.min_func = 1000000000 #минимум функции при эталлонных параметрах
        self.counter = 0 #количество вызовов функции для подсчёта ошибки для одной точки
        self.total_error = 0 #ошибка для всего набора
        self.all_totals_fi=[] #корень из ошибки для всего набора на каждом шаге работы total_residual
        self.best_fi = [] # самая лучшая (минимальная ошибка из all_totals_fi) обновляется на каждом шаге работы total_residual
        # границы для значений которые могут принимать параметры вычисл.
        #  экспериментально по постороению функции с разными параметрами в редакторе
        self.left_par1 = 0.9
        self.right_par1 = 1.6
        self.left_par2 = 0.5
        self.right_par2 = 2
        self.left_par3 = 1
        self.right_par3 = 4
        self.current_params = []
        self.best_params = []
        self.delt = delt #флаг посмотреть результат с удалением или без него
        self.need_calc = need_calc #ограничение по итерациям
        self.total_counter = 0 #сколько сделали итераций


    def count_and_parse_params(self, params): #парсим массив параметров
        n = len(params)
        if (n == 1):
            curr_param1 = params
            return curr_param1
        if (n == 2):
            curr_param1, curr_param2 = params
            return curr_param1, curr_param2
        if (n == 3):
            curr_param1, curr_param2, curr_param3 = params 
            return curr_param1, curr_param2, curr_param3

    
    def calc_and_save_func(self): #i-ой точке i-ое значение функции
        for i in range(len(self.__x)):
            func_in_x = self.func(self.__params, self.__x[i])
            self.max_func = max( func_in_x, self.max_func)
            self.min_func = min( func_in_x, self.min_func)
            self.calc_func_in_x.append(func_in_x)
    
    def vector_residual(self, params, i): #отклонение для i-ой точки в наборе
        new_res = self.func(params, self.__x[i])
        self.counter += 1
        self.vector_ras[i]= (new_res - self.calc_func_in_x[i])**2
        return (new_res - self.calc_func_in_x[i])**2

    def total_residual(self, params):#отклонение для всего набора
        total_error = 0
        self.iter += 1 
        self.total_counter += 1
        for i in range(len(self.__x)):
            res_for_vector_i = self.vector_residual(params, i)
            if res_for_vector_i != inf:
                total_error += res_for_vector_i
        self.all_totals_fi.append(sqrt(total_error))
        self.best_fi.append(min(self.all_totals_fi))
        curr_param1, curr_param2, curr_param3 = self.count_and_parse_params(params) #текущие параметры
        par1,par2,par3 = self.count_and_parse_params(self.__params) #эталонные параметры 
        sum = abs((curr_param1 - par1)/(self.left_par1 - self.right_par1)) + \
            abs((curr_param2 - par2)/(self.left_par2 - self.right_par2))+\
            abs((curr_param3 - par3)/(self.left_par3 - self.right_par3)) #нормированная сумма для параметров?
        self.current_params.append(sum)
        self.best_params.append(min(self.current_params))
        if(self.delt):
            self.Del_vector(total_error)
        return(total_error/self.curr_dim)
    
    def Del_vector(self,sum): #функция удаления
        for i in range(len(self.vector_ras)):
            self.sum_fi[i] += self.vector_ras[i]/sum #суммарная ошибка для точки при каждом вызове total_res
        if self.iter % self.step == 0 and self.__x.shape[0] > self.rec_point_count:
            for i in range(len(self.vector_ras)):
                if (self.sum_fi[i] <= self.ep * (self.iter + 1)):
                    self.__x = delete(self.__x, [i], axis=0)
                    self.vector_ras.pop(i)
                    self.sum_fi.pop(i)
                    self.curr_dim -= 1
                    break
    
    def print_x(self):
        for i in range(self.__x.shape[0]):
            print(self.__x[i])
    
    def get_func_in_x(self):
        return self.calc_func_in_x
    
    def get_best_fi(self):
        return self.best_fi
    
    def get_best_param(self):
        return self.best_params