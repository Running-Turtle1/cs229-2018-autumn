from abc import ABC, abstractmethod

# 1. 让 Vehicle 继承 ABC，使它成为一个抽象类
class Vehicle(ABC):
    """
    一个抽象的车辆类。
    它定义了所有车辆都必须具备的共通接口，但不能被直接实例化。
    """
    def __init__(self, make, model):
        self.make = make
        self.model = model
    def display_info(self):
        """这是一个普通方法，所有子类都会直接继承"""
        print(f"品牌: {self.make}, 型号: {self.model}")

    # 2. 使用 @abstractmethod 装饰器定义一个抽象方法
    #    这个方法没有实现内容 (只有 pass)，它强制子类必须自己定义
    @abstractmethod
    def move(self):
        """
        定义了“移动”的行为，但具体如何移动交给子类实现。
        """
        pass

try:
    # 你不能直接用蓝图盖房子
    generic_vehicle = Vehicle('SomeBrand', 'SomeModel')
except TypeError as e:
    print(f"错误：{e}")
    print("-> 无法实例化抽象类 Vehicle，因为它有未被实现的抽象方法 'move'")

print("-" * 30)


# Car 继承自抽象类 Vehicle
class Car(Vehicle):

    # 3. Car 必须实现 Vehicle 中所有的抽象方法，也就是 move()
    def move(self):
        print(f"轿车 {self.make} {self.model} 在马路上平稳地行驶...")


# Truck 继承自抽象类 Vehicle
class Truck(Vehicle):

    # 4. Truck 也必须实现 move()，但可以有自己的版本
    def move(self):
        print(f"卡车 {self.make} {self.model} 发出轰隆声，在高速公路上前进...")


# --- 现在可以成功创建具体的子类对象 ---
my_car = Car('Toyota', 'Corolla')
my_car.display_info()
my_car.move()  # 调用 Car 自己实现的 move 方法

print("-" * 30)

my_truck = Truck('Scania', 'R 450')
my_truck.display_info()
my_truck.move()  # 调用 Truck 自己实现的 move 方法