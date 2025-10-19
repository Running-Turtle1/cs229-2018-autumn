class Vehicle(object):
    """代表所有車輛的基礎類別"""
    def __init__(self, make, model):
        self.make = make  # 品牌
        self.model = model # 型號
        print(f"一輛 {self.make} {self.model} 被製造出來了。")

    def display_info(self):
        """顯示車輛的基本資訊"""
        print(f"品牌: {self.make}, 型號: {self.model}")


# Car 類別繼承自 Vehicle
class Car(Vehicle):
    """轎車類別，繼承自 Vehicle"""
    # 類別屬性
    wheels = 4

    def __init__(self, make, model):
        # super().__init__() 會呼叫父類別 (Vehicle) 的 __init__ 方法
        # 這樣就不用重複寫 self.make = make 和 self.model = model
        super().__init__(make, model)
        print("-> 這是一輛轎車。")

    @staticmethod
    def make_car_sound():
        """轎車的引擎聲"""
        print('VRooooooooomm!')

# Truck 類別也繼承自 Vehicle
class Truck(Vehicle):
    """卡車類別，也繼承自 Vehicle"""
    wheels = 6 # 卡車可以有不同的輪子數量

    def __init__(self, make, model, payload):
        super().__init__(make, model)
        self.payload = payload # 卡車有自己獨特的屬性：載重量
        print(f"-> 這是一輛卡車，最大載重為 {self.payload} 公斤。")

    def haul(self):
        """卡車獨有的方法：載貨"""
        print(f"卡車正在奮力載貨... 輪子數量: {self.wheels}")

# --- 範例 ---

print("--- 建立一輛轎車 ---")
my_car = Car('Honda', 'Civic')
my_car.display_info() # 這個方法是從 Vehicle 繼承來的
print(f"轎車有 {my_car.wheels} 個輪子。")
my_car.make_car_sound() # 這是 Car 自己獨有的方法
print("-" * 25)


print("\n--- 建立一輛卡車 ---")
my_truck = Truck('Volvo', 'VNL 760', 20000)
my_truck.display_info() # 這個方法也是從 Vehicle 繼承來的
print(f"卡車有 {my_truck.wheels} 個輪子。")
my_truck.haul() # 這是 Truck 自己獨有的方法
print("-" * 25)
