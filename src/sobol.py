from scipy.stats import qmc

def Sobol(dim, num_points, lower_bound, upper_bound):
    sobol = qmc.Sobol(d=dim,scramble=True)
    lower_bound = lower_bound
    upper_bound = upper_bound
    points = sobol.random(num_points)
    scale = upper_bound - lower_bound
    scaled_points = lower_bound + points * scale
    return(scaled_points)