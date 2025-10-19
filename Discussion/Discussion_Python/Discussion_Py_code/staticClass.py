# 在現代的 Python (Python 3.x) 中，class Customer: 和 class Customer(object): 沒有任何功能上的區別。
class Car(object):
    wheels = 4

    def __init__(self, make, model):
        self.make = make
        self.model = model

    @staticmethod
    def make_car_sound():
        print('VRooooooooomm!')

mustang = Car('Ford', 'Mustang')
print(mustang.wheels)
print(Car.wheels)
Car.make_car_sound()