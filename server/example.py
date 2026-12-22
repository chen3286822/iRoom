"""内置典型家庭示例场景（开放式客厅、厨房、客厅卫生间、书房、主卧、主卫、次卧）。

示例数据仅通过 GET /api/example 读取，不会写入用户 SQLite 数据库，
也不会污染真实家庭的搜索索引或备份。
"""

import copy
import math

_GROUP = "exampleHome"
_WALL_H = 2.8


def _rect_poly(x0, z0, x1, z1):
    return [
        {"x": x0, "z": z0},
        {"x": x1, "z": z0},
        {"x": x1, "z": z1},
        {"x": x0, "z": z1},
    ]


def _wall(uid, width, x, z, yaw=0.0):
    return {
        "id": uid,
        "kind": "wall",
        "size": {"width": width, "height": _WALL_H, "depth": 0.0},
        "pose": {"x": x, "y": _WALL_H / 2, "z": z, "yaw": yaw},
    }


def _aperture(uid, kind, width, height, x, z, yaw=0.0, sill=0.0):
    return {
        "id": uid,
        "kind": kind,
        "size": {"width": width, "height": height, "depth": 0.0},
        "pose": {"x": x, "y": sill + height / 2, "z": z, "yaw": yaw},
    }


def _box_walls(prefix, x0, z0, x1, z1):
    w, d = x1 - x0, z1 - z0
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    half_pi = math.pi / 2
    return [
        _wall(f"{prefix}WallN", w, cx, z0, 0.0),
        _wall(f"{prefix}WallS", w, cx, z1, 0.0),
        _wall(f"{prefix}WallW", d, x0, cz, half_pi),
        _wall(f"{prefix}WallE", d, x1, cz, half_pi),
    ]


def _item(uid, name, aliases=()):
    return {
        "id": uid,
        "name": name,
        "aliases": list(aliases),
        "confidence": None,
        "confirmedAt": "2026-01-01T00:00:00+00:00",
        "photo": None,
    }


def _container(uid, name, items):
    return {"id": uid, "name": name, "items": items}


def _furn(uid, asset, turns, name, category, w, h, d, x, z, yaw=0.0, movable=True,
          aliases=(), attributes=(), containers=(), y=None):
    return {
        "id": uid,
        "name": name,
        "category": category,
        "size": {"width": w, "height": h, "depth": d},
        "pose": {"x": x, "y": h / 2 if y is None else y, "z": z, "yaw": yaw},
        "movable": movable,
        "aliases": list(aliases),
        "attributes": list(attributes),
        "model": None,
        "sampleAsset": asset,
        "sampleYaw": turns * math.pi / 2,
        "photo": None,
        "containers": list(containers),
    }


def _decor(asset, x, y, z, scale=1):
    return dict(asset=asset, x=x, y=y, z=z, scale=scale)


def _build_rooms():
    hp = math.pi / 2

    # 1. 开放式客厅（含餐厨过渡区与玄关）：x=3.8..9.6, z=0..9.6 (55.7 m²)
    living = {
        "id": "exLiving",
        "sampleDecor": [
            _decor("planter", 7.43, .45, 7.43, 1.1),
            _decor("vase", 4.45, 1.05, 9.30),
            _decor("planter", 5.22, 1.05, 9.30, 1.3),
            _decor("vase", 6.68, .75, 1.8, .8),
        ],
        "sampleSpawn": {"x": 8.68, "z": 4.82},
        "sampleTarget": {"x": 6.1, "z": 7.2},
        "name": "开放式客厅",
        "group": _GROUP,
        "polygon": _rect_poly(3.8, 0.0, 9.6, 9.6),
        "surfaces": [
            *_box_walls("exLiv", 3.8, 0.0, 9.6, 9.6),
            _aperture("exLivWinN", "window", 3.2, 1.8, 6.7, 0.0, 0.0, sill=0.6),
            _aperture("exLivEntry", "door", 1.0, 2.2, 6.7, 9.6, 0.0),
            _aperture("exLivOpenKit", "opening", 2.2, 2.4, 3.8, 1.8, hp),
            _aperture("exLivDoorGBath", "door", 0.85, 2.1, 3.8, 4.8, hp),
            _aperture("exLivDoorGBed", "door", 0.90, 2.1, 3.8, 7.0, hp),
            _aperture("exLivDoorStudy", "door", 0.90, 2.1, 9.6, 2.2, hp),
            _aperture("exLivDoorMBed", "door", 0.90, 2.1, 9.6, 4.4, hp),
        ],
        "furniture": [
            _furn("exLivDining", "dining", 0, "餐桌", "table", 1.6, 0.75, 0.9, 6.3, 1.8,
                  aliases=["饭桌", "长餐桌"], attributes=["实木", "胡桃色"]),
            _furn("exLivChairN", "chair", 0, "餐椅（北）", "chair", 0.46, 0.84, 0.46, 6.3, 0.98,
                  aliases=["椅子"], attributes=["布艺", "浅灰"]),
            _furn("exLivChairS", "chair", 0, "餐椅（南）", "chair", 0.46, 0.84, 0.46, 6.3, 2.62, yaw=math.pi,
                  aliases=["椅子"], attributes=["布艺", "浅灰"]),
            _furn("exLivSideboard", "buffet", -1, "餐边柜", "storage", 0.45, 0.96, 1.25, 9.22, 0.95, movable=False,
                  aliases=["茶水柜", "边柜"], attributes=["原木", "白门"], containers=[
                      _container("exLivSideTop", "上层抽屉", [
                          _item("exItTissue", "抽纸", ["纸巾", "面巾纸"]),
                          _item("exItToothpick", "牙签盒", ["牙签"]),
                          _item("exItOpener", "红酒开瓶器", ["开瓶器", "起子"]),
                          _item("exItMat", "隔热餐垫", ["餐垫"]),
                      ]),
                      _container("exLivSideLow", "下层柜门", [
                          _item("exItTea", "龙井茶叶罐", ["茶叶", "绿茶"]),
                          _item("exItCoffee", "咖啡豆", ["手冲咖啡"]),
                          _item("exItThermos", "保温杯", ["水杯", "随行杯"]),
                          _item("exItTeaSet", "功夫茶具", ["茶壶", "茶杯"]),
                      ]),
                  ]),
            _furn("exLivSofa", "sofa", 0, "布艺沙发", "sofa", 0.95, 0.85, 2.4, 6.1, 7.2,
                  aliases=["三人沙发", "大沙发"], attributes=["米白色", "棉麻"]),
            _furn("exLivCoffeeTable", "coffee", 0, "原木茶几", "table", 0.72, 0.45, 1.25, 7.45, 7.2,
                  aliases=["茶几", "矮桌"], attributes=["浅橡木"], containers=[
                      _container("exLivCTDrawer", "茶几抽屉", [
                          _item("exItTvRemote", "电视遥控器", ["遥控器", "遥控板"]),
                          _item("exItAcRemote", "空调遥控器", ["空调遥控"]),
                          _item("exItNailClip", "指甲剪", ["指甲刀"]),
                          _item("exItBandAid", "创可贴", ["止血贴"]),
                          _item("exItLipBalm", "润唇膏", ["唇膏"]),
                      ]),
                  ]),
            _furn("exLivTvCabinet", "console", -1, "电视柜", "storage", 0.42, 0.50, 2.1, 9.22, 7.2, movable=False,
                  aliases=["视听柜", "地柜"], attributes=["白色", "哑光"], containers=[
                      _container("exLivTvLeft", "左侧抽屉", [
                          _item("exItGamepad", "游戏手柄", ["手柄", "控制器"]),
                          _item("exItHdmi", "HDMI 高清线", ["视频线", "连接线"]),
                          _item("exItBattery", "5号备用电池", ["电池", "干电池"]),
                      ]),
                      _container("exLivTvRight", "右侧柜门", [
                          _item("exItRouter", "Wi-Fi 路由器", ["路由器", "光猫"]),
                          _item("exItLan", "备用网线", ["网线"]),
                          _item("exItManual", "家电说明书", ["说明书", "保修卡"]),
                      ]),
                  ]),
            _furn("exLivTv", "tv", -1, "壁挂电视", "television", 0.08, 0.88, 1.5, 9.53, 7.2, movable=False,
                  aliases=["电视机", "65寸电视"], attributes=["黑色", "4K"], y=1.35),
            _furn("exLivShoeCab", "buffet", 2, "玄关鞋柜", "storage", 1.5, 1.05, 0.38, 4.8, 9.32, movable=False,
                  aliases=["鞋柜", "入户柜"], attributes=["奶白", "原木台面"], containers=[
                      _container("exLivShoeTop", "玄关小抽屉", [
                          _item("exItKeys", "家门钥匙", ["钥匙", "钥匙串"]),
                          _item("exItAccessCard", "小区门禁卡", ["门禁卡", "门卡"]),
                          _item("exItMask", "一次性口罩", ["口罩"]),
                          _item("exItUmbrella", "折叠晴雨伞", ["雨伞", "折叠伞"]),
                      ]),
                      _container("exLivShoeLow", "下层鞋格", [
                          _item("exItSneakers", "运动鞋", ["跑鞋"]),
                          _item("exItSlippers", "居家拖鞋", ["拖鞋"]),
                          _item("exItShoeHorn", "木质鞋拔子", ["鞋拔"]),
                      ]),
                  ]),
            _furn("exLivHallCab", "wardrobe", 2, "客厅收纳高柜", "storage", 1.2, 2.0, 0.38, 8.5, 9.32, movable=False,
                  aliases=["储物柜", "杂物柜"], attributes=["浅灰", "无把手"], containers=[
                      _container("exLivToolBox", "中层工具格", [
                          _item("exItScrewdriver", "螺丝刀套装", ["工具箱", "螺丝刀"]),
                          _item("exItTape", "卷尺", ["皮尺", "测量尺"]),
                          _item("exItMedKit", "家庭急救药箱", ["药箱", "医药箱", "感冒药"]),
                      ]),
                  ]),
        ],
    }

    # 2. 厨房：x=0..3.8, z=0..3.6 (13.7 m²)
    kitchen = {
        "id": "exKitchen",
        "sampleDecor": [
            _decor("planter", .42, .88, .75),
        ],
        "sampleSpawn": {"x": 3.42, "z": 2.43},
        "sampleTarget": {"x": 1.52, "z": 0.7},
        "name": "厨房",
        "group": _GROUP,
        "polygon": _rect_poly(0.0, 0.0, 3.8, 3.6),
        "surfaces": [
            *_box_walls("exKit", 0.0, 0.0, 3.8, 3.6),
            _aperture("exKitWinN", "window", 1.5, 1.2, 1.9, 0.0, 0.0, sill=1.0),
            _aperture("exKitOpenLiv", "opening", 2.2, 2.4, 3.8, 1.8, hp),
        ],
        "furniture": [
            _furn("exKitFridge", "fridge", 2, "双门冰箱", "refrigerator", 0.9, 1.82, 0.72, 0.58, 2.95, movable=False,
                  aliases=["电冰箱", "对开门冰箱"], attributes=["银灰色", "风冷无霜"], containers=[
                      _container("exKitFridgeCool", "冷藏室", [
                          _item("exItMilk", "鲜牛奶", ["牛奶"]),
                          _item("exItEgg", "鸡蛋", ["土鸡蛋"]),
                          _item("exItYogurt", "原味酸奶", ["酸奶"]),
                          _item("exItVeg", "西兰花与青菜", ["蔬菜", "青菜"]),
                      ]),
                      _container("exKitFridgeFreeze", "冷冻室", [
                          _item("exItDumpling", "速冻水饺", ["饺子", "水饺"]),
                          _item("exItSteak", "牛排", ["冷冻牛排"]),
                          _item("exItIceCream", "冰淇淋", ["雪糕"]),
                      ]),
                  ]),
            _furn("exKitCounter", "buffet", 1, "料理台橱柜", "storage", 0.65, 0.88, 1.8, 0.42, 1.35, movable=False,
                  aliases=["橱柜", "操作台"], attributes=["白色岩板", "浅灰柜门"], containers=[
                      _container("exKitSpice", "调料抽屉", [
                          _item("exItSoyLight", "生抽酱油", ["生抽", "酱油"]),
                          _item("exItSoyDark", "老抽", ["红烧酱油"]),
                          _item("exItOyster", "蚝油", ["耗油"]),
                          _item("exItOil", "花生食用油", ["食用油", "炒菜油"]),
                          _item("exItSalt", "食用盐与白糖", ["盐", "白糖"]),
                      ]),
                      _container("exKitCutlery", "餐具抽屉", [
                          _item("exItChopsticks", "木筷子", ["筷子"]),
                          _item("exItSpoon", "汤勺", ["勺子"]),
                          _item("exItKnife", "菜刀", ["切菜刀"]),
                          _item("exItScissorsKit", "厨房剪刀", ["剪刀"]),
                      ]),
                      _container("exKitUpper", "上部吊柜", [
                          _item("exItRiceCooker", "电饭煲", ["电饭锅"]),
                          _item("exItWrap", "保鲜膜", ["保鲜袋"]),
                          _item("exItBakePaper", "烘焙油纸", ["锡纸", "油纸"]),
                      ]),
                  ]),
            _furn("exKitSink", "kitchen", 0, "厨房水槽", "sink", 0.85, 0.88, 0.65, 1.55, 0.42, movable=False,
                  aliases=["洗菜池", "水池"], attributes=["不锈钢", "大单槽"]),
            _furn("exKitStove", "stove", 0, "燃气灶", "stove", 0.80, 0.88, 0.65, 2.55, 0.42, movable=False,
                  aliases=["煤气灶", "灶台"], attributes=["黑色钢化玻璃", "双灶"]),
            _furn("exKitOven", "oven", 2, "嵌入式烤箱", "oven", 0.65, 0.88, 0.62, 1.65, 3.22, movable=False,
                  aliases=["电烤箱", "蒸烤箱"], attributes=["黑色玻璃"]),
            _furn("exKitDishwasher", "dishwasher", 2, "洗碗机", "dishwasher", 0.65, 0.85, 0.62, 2.45, 3.22, movable=False,
                  aliases=["嵌入式洗碗机"], attributes=["银灰色"]),
        ],
    }

    # 3. 客厅卫生间：x=0..3.8, z=3.6..6.0 (9.1 m²)
    guest_bath = {
        "id": "exGuestBath",
        "sampleSpawn": {"x": 3.44, "z": 4.84},
        "sampleTarget": {"x": 1.26, "z": 4.53},
        "name": "客厅卫生间",
        "group": _GROUP,
        "polygon": _rect_poly(0.0, 3.6, 3.8, 6.0),
        "surfaces": [
            *_box_walls("exGBath", 0.0, 3.6, 3.8, 6.0),
            _aperture("exGBathWinW", "window", 0.8, 0.9, 0.0, 4.8, hp, sill=1.3),
            _aperture("exGBathDoorLiv", "door", 0.85, 2.1, 3.8, 4.8, hp),
        ],
        "furniture": [
            _furn("exGBathToilet", "toilet", 0, "智能马桶", "toilet", 0.45, 0.76, 0.70, 0.65, 4.08, movable=False,
                  aliases=["马桶", "坐便器"], attributes=["陶瓷白"]),
            _furn("exGBathSink", "sink", 0, "洗手台", "sink", 0.92, 0.85, 0.52, 2.05, 3.96, movable=False,
                  aliases=["洗脸盆", "面盆"], attributes=["陶瓷白", "岩板台面"]),
            _furn("exGBathCabinet", "vanity", 2, "镜柜与浴柜", "storage", 0.92, 1.85, 0.42, 2.05, 5.72, movable=False,
                  aliases=["浴室柜", "镜柜"], attributes=["白色", "防潮"], containers=[
                      _container("exGBathMirror", "镜柜", [
                          _item("exItGBBrush", "电动牙刷与牙膏", ["牙刷", "牙膏"]),
                          _item("exItGBWash", "洗面奶", ["洁面乳"]),
                          _item("exItGBRazor", "剃须刀", ["刮胡刀"]),
                          _item("exItGBHandCream", "护手霜", ["润手霜"]),
                      ]),
                      _container("exGBathLower", "下层浴柜", [
                          _item("exItGBPaper", "备用卷纸", ["卫生纸", "厕纸", "纸巾"]),
                          _item("exItGBSoap", "洗手液补充装", ["洗手液"]),
                          _item("exItGBCleaner", "洁厕清洁剂", ["清洁剂", "消毒液"]),
                      ]),
                  ]),
            _furn("exGBathWasher", "washer", 2, "洗烘一体机", "washerDryer", 0.64, 0.90, 0.64, 0.58, 5.56, movable=False,
                  aliases=["洗衣机", "烘干机"], attributes=["深空灰", "滚筒"], containers=[
                      _container("exGBathWashTop", "顶部收纳篮", [
                          _item("exItDetergent", "洗衣液", ["洗涤剂"]),
                          _item("exItSoftener", "衣物柔顺剂", ["柔顺剂"]),
                          _item("exItBeads", "留香珠", ["洗衣凝珠"]),
                      ]),
                  ]),
        ],
    }

    # 4. 次卧：x=0..3.8, z=6.0..9.6 (13.7 m²)
    guest_bed = {
        "id": "exGuestBed",
        "sampleDecor": [
            _decor("vase", .5, .52, 6.95, .65),
        ],
        "sampleSpawn": {"x": 3.22, "z": 7.16},
        "sampleTarget": {"x": 1.2, "z": 8.2},
        "name": "次卧",
        "group": _GROUP,
        "polygon": _rect_poly(0.0, 6.0, 3.8, 9.6),
        "surfaces": [
            *_box_walls("exGBed", 0.0, 6.0, 3.8, 9.6),
            _aperture("exGBedWinW", "window", 1.8, 1.4, 0.0, 7.8, hp, sill=0.8),
            _aperture("exGBedDoorLiv", "door", 0.90, 2.1, 3.8, 7.0, hp),
        ],
        "furniture": [
            _furn("exGBedBed", "bed", 1, "次卧床", "bed", 2.0, 0.58, 1.55, 1.2, 8.2,
                  aliases=["单人双人床", "客房床"], attributes=["浅灰布艺", "1.5米"]),
            _furn("exGBedNightstand", "drawer", 1, "床头柜", "storage", 0.50, 0.52, 0.45, 0.50, 6.95,
                  aliases=["床边柜"], attributes=["原木色"], containers=[
                      _container("exGBedNSDrawer", "床头柜抽屉", [
                          _item("exItGBCharger", "手机充电器", ["充电器", "充电头"]),
                          _item("exItGBEyeMask", "遮光眼罩", ["眼罩"]),
                          _item("exItGBEarphone", "蓝牙耳机", ["耳机"]),
                          _item("exItGBLozenge", "润喉糖", ["薄荷糖"]),
                      ]),
                  ]),
            _furn("exGBedWardrobe", "wardrobe", 0, "次卧衣柜", "storage", 1.65, 2.25, 0.58, 1.92, 6.36, movable=False,
                  aliases=["衣橱", "大衣柜"], attributes=["奶白", "哑光"], containers=[
                      _container("exGBedHang", "挂衣区", [
                          _item("exItGBDown", "羽绒服", ["冬装外套"]),
                          _item("exItGBTrench", "卡其风衣", ["风衣", "外套"]),
                          _item("exItGBShirt", "纯棉衬衫", ["衬衫"]),
                      ]),
                      _container("exGBedFold", "叠放层", [
                          _item("exItGBSheet", "备用四件套", ["床单", "被套"]),
                          _item("exItGBSweater", "换季毛衣", ["毛衣", "针织衫"]),
                      ]),
                      _container("exGBedDraw", "底部抽屉", [
                          _item("exItGBSocks", "棉袜", ["袜子"]),
                          _item("exItGBScarf", "羊绒围巾与帽子", ["围巾", "帽子"]),
                      ]),
                  ]),
            _furn("exGBedDesk", "desk", -1, "梳妆书桌", "table", 0.65, 0.76, 1.0, 3.35, 8.95,
                  aliases=["梳妆台", "小书桌"], attributes=["白色", "原木腿"]),
        ],
    }

    # 5. 书房：x=9.6..14.0, z=0..3.4 (15.0 m²)
    study = {
        "id": "exStudy",
        "sampleDecor": [
            _decor("planter", 12.5, .75, .72),
        ],
        "sampleSpawn": {"x": 10.05, "z": 2.14},
        "sampleTarget": {"x": 12.27, "z": 1.23},
        "name": "书房",
        "group": _GROUP,
        "polygon": _rect_poly(9.6, 0.0, 14.0, 3.4),
        "surfaces": [
            *_box_walls("exStudy", 9.6, 0.0, 14.0, 3.4),
            _aperture("exStudyWinN", "window", 2.0, 1.4, 11.8, 0.0, 0.0, sill=0.8),
            _aperture("exStudyDoorLiv", "door", 0.90, 2.1, 9.6, 2.2, hp),
        ],
        "furniture": [
            _furn("exStudyDesk", "desk", 0, "实木书桌", "table", 1.65, 0.75, 0.75, 11.9, 0.72,
                  aliases=["写字台", "电脑桌", "办公桌"], attributes=["北美黑胡桃", "实木"], containers=[
                      _container("exStudyDeskL", "桌面左侧抽屉", [
                          _item("exItNotebook", "精装笔记本", ["笔记本", "记事本"]),
                          _item("exItPen", "中性签字笔", ["笔", "水笔"]),
                          _item("exItStapler", "订书机", ["订书钉"]),
                          _item("exItUsb", "备份 U盘", ["U盘", "优盘", "闪存盘"]),
                          _item("exItStudyScissor", "办公剪刀", ["剪刀"]),
                      ]),
                      _container("exStudyDeskR", "桌面右侧抽屉", [
                          _item("exItCamBat", "相机电池", ["备用电池"]),
                          _item("exItCardReader", "SD 读卡器", ["读卡器"]),
                          _item("exItTypeC", "Type-C 数据线", ["充电线", "数据线"]),
                          _item("exItEarplug", "隔音耳塞", ["耳塞"]),
                      ]),
                  ]),
            _furn("exStudyChair", "office", 2, "人体工学椅", "chair", 0.64, 1.15, 0.64, 11.9, 1.62,
                  aliases=["电脑椅", "办公椅"], attributes=["黑色网布"]),
            _furn("exStudyBookshelf", "shelf", -1, "通顶书柜", "storage", 0.45, 2.35, 2.25, 13.68, 1.98, movable=False,
                  aliases=["书架", "文件柜"], attributes=["深胡桃", "玻璃门"], containers=[
                      _container("exStudyShelfTop", "上层书格", [
                          _item("exItBooksDesign", "建筑与设计画册", ["设计书", "书"]),
                          _item("exItBooksNovel", "文学小说合集", ["小说"]),
                          _item("exItDict", "现代汉语词典", ["词典", "工具书"]),
                      ]),
                      _container("exStudyShelfDoc", "证件文件盒", [
                          _item("exItHouseCert", "房产证", ["不动产权证"]),
                          _item("exItHukou", "户口本", ["居民户口簿"]),
                          _item("exItInsurance", "车辆与家庭保单", ["保单", "保险单"]),
                          _item("exItMedical", "年度体检报告", ["体检报告"]),
                      ]),
                      _container("exStudyShelfDraw", "下层保密抽屉", [
                          _item("exItStudyPassport", "护照复印件与备份照片", ["护照照片", "证件照"]),
                          _item("exItIdCopy", "身份证复印件", ["身份证"]),
                          _item("exItSeal", "个人印章", ["印章", "私章"]),
                      ]),
                  ]),
            _furn("exStudyCredenza", "buffet", 2, "阅读边柜", "storage", 1.25, 0.90, 0.45, 10.95, 3.06, movable=False,
                  aliases=["矮柜", "打印机柜"], attributes=["原木", "百叶门"], containers=[
                      _container("exStudyCredTop", "打印耗材层", [
                          _item("exItPaperA4", "A4 打印纸", ["打印纸", "白纸"]),
                          _item("exItInk", "打印机墨盒", ["墨盒", "硒鼓"]),
                      ]),
                  ]),
        ],
    }

    # 6. 主卧：x=9.6..14.0, z=3.4..7.2 (16.7 m²)
    master_bed = {
        "id": "exMasterBed",
        "sampleDecor": [
            _decor("planter", 13.68, .52, 3.8),
        ],
        "sampleSpawn": {"x": 10.1, "z": 6.43},
        "sampleTarget": {"x": 12.65, "z": 5.05},
        "name": "主卧",
        "group": _GROUP,
        "polygon": _rect_poly(9.6, 3.4, 14.0, 7.2),
        "surfaces": [
            *_box_walls("exMBed", 9.6, 3.4, 14.0, 7.2),
            _aperture("exMBedWinE", "window", 2.2, 1.6, 14.0, 5.3, hp, sill=0.7),
            _aperture("exMBedDoorLiv", "door", 0.90, 2.1, 9.6, 4.4, hp),
            _aperture("exMBedDoorMBath", "door", 0.85, 2.1, 10.8, 7.2, 0.0),
        ],
        "furniture": [
            _furn("exMBedBed", "bed", -1, "双人大床", "bed", 2.0, 0.62, 1.80, 12.65, 5.05,
                  aliases=["主卧床", "1.8米大床"], attributes=["胡桃木", "软包床头"]),
            _furn("exMBedNightstand", "drawer", -1, "主卧床头柜", "storage", 0.48, 0.52, 0.44, 13.68, 3.80,
                  aliases=["床头柜"], attributes=["胡桃木"], containers=[
                      _container("exMBedNSDrawer", "床头柜抽屉", [
                          _item("exItGlasses", "防蓝光眼镜", ["眼镜"]),
                          _item("exItMBCharger", "床头充电线", ["充电线", "数据线"]),
                          _item("exItMBLip", "夜间润唇膏", ["唇膏"]),
                          _item("exItBedBook", "睡前读物", ["书", "杂志"]),
                      ]),
                  ]),
            _furn("exMBedWardrobe", "wardrobe", 0, "步入式大衣柜", "storage", 2.05, 2.35, 0.56, 11.75, 3.72, movable=False,
                  aliases=["主卧衣柜", "衣橱"], attributes=["浅米色", "通顶移门"], containers=[
                      _container("exMBedTop", "上层行李格", [
                          _item("exItSuitcase", "24寸登机行李箱", ["行李箱", "拉杆箱"]),
                          _item("exItQuilt", "加厚冬被", ["棉被", "羽绒被"]),
                      ]),
                      _container("exMBedDraw1", "证件与贵重抽屉", [
                          _item("exItPassport", "护照", ["Travel passport", "中国护照"]),
                          _item("exItHKPass", "港澳通行证", ["通行证"]),
                          _item("exItBankCard", "备用银行卡", ["银行卡"]),
                          _item("exItJewelry", "首饰盒", ["戒指", "项链"]),
                      ]),
                      _container("exMBedDraw2", "日常衣物抽屉", [
                          _item("exItPajama", "真丝睡衣", ["睡衣", "家居服"]),
                          _item("exItBelt", "皮带与领带", ["皮带", "领带"]),
                      ]),
                      _container("exMBedHang", "挂衣区", [
                          _item("exItSuit", "深灰西装", ["西装", "正装"]),
                          _item("exItCoat", "羊绒大衣", ["大衣", "外套"]),
                          _item("exItDress", "连衣裙", ["裙子"]),
                      ]),
                  ]),
            _furn("exMBedChair", "lounge", 2, "单人休闲椅", "chair", 0.68, 0.82, 0.68, 12.65, 6.68, yaw=-0.2,
                  aliases=["扶手椅", "阅读椅"], attributes=["焦糖色", "皮质"]),
        ],
    }

    # 7. 主卫（位于主卧内）：x=9.6..14.0, z=7.2..9.6 (10.6 m²)
    master_bath = {
        "id": "exMasterBath",
        "sampleSpawn": {"x": 10.15, "z": 7.88},
        "sampleTarget": {"x": 12.77, "z": 8.34},
        "name": "主卫",
        "group": _GROUP,
        "polygon": _rect_poly(9.6, 7.2, 14.0, 9.6),
        "surfaces": [
            *_box_walls("exMBath", 9.6, 7.2, 14.0, 9.6),
            _aperture("exMBathWinE", "window", 0.9, 1.0, 14.0, 8.4, hp, sill=1.2),
            _aperture("exMBathDoorMBed", "door", 0.85, 2.1, 10.8, 7.2, 0.0),
        ],
        "furniture": [
            _furn("exMBathToilet", "toilet", 2, "主卫智能马桶", "toilet", 0.46, 0.76, 0.72, 10.12, 9.05, movable=False,
                  aliases=["马桶", "坐便器"], attributes=["陶瓷白"]),
            _furn("exMBathSink", "double", 0, "双台盆洗手台", "sink", 1.4, 0.85, 0.54, 12.65, 7.58, movable=False,
                  aliases=["洗手台", "双人面盆"], attributes=["大理石白", "金色龙头"]),
            _furn("exMBathTub", "tub", 0, "独立浴缸", "bathtub", 1.65, 0.58, 0.80, 13.0, 9.02, movable=False,
                  aliases=["浴缸", "泡澡缸"], attributes=["亚克力白"]),
            _furn("exMBathCabinet", "vanity", 2, "主卫浴室柜", "storage", 0.92, 1.85, 0.44, 11.25, 9.28, movable=False,
                  aliases=["主卫镜柜", "洗漱柜"], attributes=["白色", "胡桃木抽屉"], containers=[
                      _container("exMBathSkin", "护肤抽屉", [
                          _item("exItCream", "保湿面霜", ["面霜"]),
                          _item("exItSerum", "精华液", ["护肤精华"]),
                          _item("exItSunscreen", "防晒霜", ["防晒"]),
                          _item("exItCottonPad", "棉签与化妆棉", ["棉签", "化妆棉"]),
                      ]),
                      _container("exMBathLow", "下层柜子", [
                          _item("exItTowel", "纯棉浴巾", ["浴巾", "毛巾"]),
                          _item("exItHairDryer", "吹风机", ["电吹风"]),
                          _item("exItCurler", "卷发棒", ["直发夹"]),
                          _item("exItShampoo", "洗发水与沐浴露", ["洗发水", "沐浴露"]),
                      ]),
                  ]),
        ],
    }

    return [living, kitchen, guest_bath, guest_bed, study, master_bed, master_bath]


_EXAMPLE_ROOMS = _build_rooms()


def example_state():
    """返回独立的示例家庭状态副本，isExample=True 标识仅供预览体验。"""
    return {
        "revision": 0,
        "home": "示例家庭",
        "floor": "三室两卫一厨一书房",
        "rooms": copy.deepcopy(_EXAMPLE_ROOMS),
        "layouts": [],
        "ai": False,
        "provider": None,
        "isExample": True,
    }
