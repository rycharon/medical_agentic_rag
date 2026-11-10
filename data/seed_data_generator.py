"""
================================================================================
3C 数码硬件与售后合规知识库种子数据生成器 (Seed Data Generator)
================================================================================
本脚本用于构建工业级 3C 数码与售后合规双轨数据底座：
1. 结构化产品目录 (raw/products.json)：覆盖 CPU、主板、显卡、电源、内存、散热器、笔记本、手机等。
2. 售后合规政策 (raw/policies.json)：涵盖 7天无理由退货红线、15天换新、三包质保年限、个人送保与拒保判定。
3. 非结构化 Markdown 语料 (docs/*.md)：面向 Milvus 向量切块与父文档回填（Parent-Child Retrieval）。
4. 知识图谱导入资源 (cypher/)：
   - nodes.csv & relationships.csv：用于 Neo4j 批量导入的结构化实体与关系拓扑。
   - init_schema.cypher：包含唯一性约束（Uniqueness Constraint）与全文索引（Fulltext Index）。
   - neo4j_import.cypher：通过 LOAD CSV 高效导入图数据。

面试核心考点：
- 为什么需要同时生成 Markdown 和 图谱数据？
  “文本擅长语义模糊检索与细节长文理解，图谱擅长显式拓扑关系（如插槽兼容、功耗搭配）与硬性规则约束（如激活拒退货）。
   双轨数据建模是 Agentic GraphRAG 实现精准问答与杜绝幻觉的基石。”
================================================================================
"""

import os
import csv
import json
from pathlib import Path
from typing import List, Dict, Any

# 路径常量定义
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw"
DOCS_DIR = BASE_DIR / "docs"
CYPHER_DIR = BASE_DIR / "cypher"

# 确保目标目录存在
RAW_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)
CYPHER_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. 3C 数码硬件详细商品目录数据 (含真实规格、兼容约束与售后政策外键)
# ==============================================================================
PRODUCTS: List[Dict[str, Any]] = [
    # ---------- 独立显卡 (GPU) ----------
    {
        "id": "prod_gpu_4070",
        "name": "影驰 GeForce RTX 4070 金属大师 12G 独立显卡",
        "category": "独立显卡",
        "brand": "影驰 (Galaxy)",
        "price": 4799,
        "specs": {
            "vram": "12GB GDDR6X",
            "tdp": "200W",
            "interface": "PCIe 4.0 x16",
            "recommended_power": "650W",
            "dimensions": "311 x 125 x 48 mm",
            "power_connector": "单 8-pin"
        },
        "key_specs_summary": "12GB GDDR6X显存, 200W TDP, 建议650W电源, 长度311mm",
        "warranty_summary": "3年全国联保, 支持个人送保",
        "policy_id": "policy_gpu_standard",
        "compatible_sockets": [],
        "required_power_watts": 650
    },
    {
        "id": "prod_gpu_4080s",
        "name": "七彩虹 iGame GeForce RTX 4080 SUPER Vulcan 16G 显卡",
        "category": "独立显卡",
        "brand": "七彩虹 (Colorful)",
        "price": 8499,
        "specs": {
            "vram": "16GB GDDR6X",
            "tdp": "320W",
            "interface": "PCIe 4.0 x16",
            "recommended_power": "850W",
            "dimensions": "348 x 159 x 70 mm",
            "power_connector": "16-pin (12VHPWR)"
        },
        "key_specs_summary": "16GB GDDR6X显存, 320W TDP, 建议850W电源, 长度348mm(需大机箱)",
        "warranty_summary": "3年全国联保, 支持个人送保及上门服务",
        "policy_id": "policy_gpu_standard",
        "compatible_sockets": [],
        "required_power_watts": 850
    },
    {
        "id": "prod_gpu_4090",
        "name": "华硕 ROG STRIX GeForce RTX 4090 24G 旗舰显卡",
        "category": "独立显卡",
        "brand": "华硕ROG (ASUS)",
        "price": 15999,
        "specs": {
            "vram": "24GB GDDR6X",
            "tdp": "450W",
            "interface": "PCIe 4.0 x16",
            "recommended_power": "1000W",
            "dimensions": "357 x 149 x 70 mm",
            "power_connector": "16-pin (12VHPWR)"
        },
        "key_specs_summary": "24GB GDDR6X显存, 450W TDP(瞬态峰值600W), 建议1000W电源, 长度357mm",
        "warranty_summary": "3年全国联保, 凭序列号支持个人送保",
        "policy_id": "policy_gpu_standard",
        "compatible_sockets": [],
        "required_power_watts": 1000
    },

    # ---------- 台式机处理器 (CPU) ----------
    {
        "id": "prod_cpu_14700k",
        "name": "Intel 酷睿 i7-14700K 盒装处理器",
        "category": "台式机处理器",
        "brand": "Intel",
        "price": 2899,
        "specs": {
            "cores": "20核28线程 (8P+12E)",
            "max_frequency": "5.6GHz",
            "socket": "LGA1700",
            "tdp": "125W-253W",
            "ram_support": "DDR5 5600 / DDR4 3200",
            "pcie_support": "PCIe 5.0"
        },
        "key_specs_summary": "20核28线程, 最大睿频5.6GHz, LGA1700插槽, 满载功耗253W(建议360水冷)",
        "warranty_summary": "3年全国联保, 盒装正品支持个人送保",
        "policy_id": "policy_cpu_standard",
        "socket": "LGA1700",
        "ram_generation": ["DDR5", "DDR4"]
    },
    {
        "id": "prod_cpu_7800x3d",
        "name": "AMD 锐龙 7 7800X3D 盒装处理器 (游戏神U)",
        "category": "台式机处理器",
        "brand": "AMD",
        "price": 2699,
        "specs": {
            "cores": "8核16线程",
            "max_frequency": "5.0GHz",
            "socket": "AM5",
            "tdp": "120W",
            "ram_support": "仅支持 DDR5",
            "l3_cache": "96MB 3D V-Cache"
        },
        "key_specs_summary": "8核16线程, 96MB 3D缓存, AM5插槽(仅支持DDR5), 低功耗发热低(双塔风冷即可)",
        "warranty_summary": "3年全国联保, 凭序列号联保",
        "policy_id": "policy_cpu_standard",
        "socket": "AM5",
        "ram_generation": ["DDR5"]
    },

    # ---------- 电脑主板 (Motherboard) ----------
    {
        "id": "prod_mb_b760m",
        "name": "华硕 TUF GAMING B760M-PLUS WIFI 重炮手主板",
        "category": "电脑主板",
        "brand": "华硕 (ASUS)",
        "price": 1099,
        "specs": {
            "socket": "LGA1700",
            "form_factor": "M-ATX",
            "ram_slots": "4 x DDR5 (最高支持7200MHz+)",
            "pcie_slots": "PCIe 5.0 x16",
            "power_design": "12+1供电模组"
        },
        "key_specs_summary": "LGA1700插槽(兼容13/14代酷睿), M-ATX板型, 支持DDR5内存, PCIe 5.0插槽",
        "warranty_summary": "3年质保, 支持个人送保及1年换新",
        "policy_id": "policy_general_hardware",
        "socket": "LGA1700",
        "ram_generation": "DDR5"
    },
    {
        "id": "prod_mb_b650m",
        "name": "微星 MAG B650M MORTAR WIFI 迫击炮主板",
        "category": "电脑主板",
        "brand": "微星 (MSI)",
        "price": 1199,
        "specs": {
            "socket": "AM5",
            "form_factor": "M-ATX",
            "ram_slots": "4 x DDR5",
            "pcie_slots": "PCIe 4.0 x16",
            "power_design": "12+2+1供电模组"
        },
        "key_specs_summary": "AM5插槽(兼容AMD 7000/8000/9000系列), M-ATX板型, 仅支持DDR5内存",
        "warranty_summary": "3年质保, 支持个人送保",
        "policy_id": "policy_general_hardware",
        "socket": "AM5",
        "ram_generation": "DDR5"
    },

    # ---------- 机箱电源 (PSU) ----------
    {
        "id": "prod_psu_650w",
        "name": "长城 G6 650W 金牌全模组电源",
        "category": "机箱电源",
        "brand": "长城 (GreatWall)",
        "price": 439,
        "specs": {
            "rated_power": "650W",
            "certification": "80 PLUS 金牌",
            "modular": "全模组",
            "pcie_interface": "常规 PCIe 8-pin x 2"
        },
        "key_specs_summary": "额定650W, 80PLUS金牌认证, 适配RTX 4070及以下显卡",
        "warranty_summary": "5年质保, 前3年换新",
        "policy_id": "policy_psu_standard",
        "rated_watts": 650
    },
    {
        "id": "prod_psu_850w",
        "name": "海韵 FOCUS GX-850 850W ATX3.0 金牌全模组电源",
        "category": "机箱电源",
        "brand": "海韵 (Seasonic)",
        "price": 899,
        "specs": {
            "rated_power": "850W",
            "certification": "80 PLUS 金牌",
            "standard": "ATX 3.0 / PCIe 5.0 原生16pin 12VHPWR",
            "capacitor": "全日系电容"
        },
        "key_specs_summary": "额定850W, ATX 3.0标准, 原生12VHPWR线, 完美搭配RTX 4080S / i7-14700K",
        "warranty_summary": "10年质保换新, 严禁混用第三方模组线",
        "policy_id": "policy_psu_standard",
        "rated_watts": 850
    },
    {
        "id": "prod_psu_1000w",
        "name": "振华 LEADEX VII 1000W ATX3.0 金牌全模组电源",
        "category": "机箱电源",
        "brand": "振华 (Super Flower)",
        "price": 1299,
        "specs": {
            "rated_power": "1000W",
            "certification": "80 PLUS 金牌",
            "standard": "ATX 3.0, 双倍瞬时峰值承载",
            "fan": "智能温控风扇"
        },
        "key_specs_summary": "额定1000W, 原生PCIe 5.0接口, 旗舰RTX 4090及超频平台必备",
        "warranty_summary": "10年联保, 质保期内免费换新",
        "policy_id": "policy_psu_standard",
        "rated_watts": 1000
    },

    # ---------- 内存条 (RAM) ----------
    {
        "id": "prod_ram_ddr5_6000",
        "name": "海盗船 复仇者 DDR5 6000MHz 32GB (16Gx2) 内存套条",
        "category": "内存条",
        "brand": "美商海盗船 (Corsair)",
        "price": 729,
        "specs": {
            "generation": "DDR5",
            "capacity": "32GB (16GB x 2)",
            "frequency": "6000MHz",
            "timing": "CL30-36-36-76",
            "support": "Intel XMP 3.0 & AMD EXPO 双认证"
        },
        "key_specs_summary": "DDR5 6000MHz低时序CL30, 32GB双通道, 支持B760/Z790/B650主板一键开启XMP/EXPO",
        "warranty_summary": "终身质保 (全国联保)",
        "policy_id": "policy_general_hardware",
        "ram_generation": "DDR5"
    },

    # ---------- 散热器 (Cooler) ----------
    {
        "id": "prod_cooler_360",
        "name": "瓦尔基里 VK A360 一体式水冷散热器",
        "category": "散热器",
        "brand": "瓦尔基里 (VALKYRIE)",
        "price": 499,
        "specs": {
            "type": "360mm 一体式水冷",
            "cooling_capacity": "支持最高 300W 功耗压制",
            "compatibility": "LGA1700 / AM5 / AM4",
            "features": "磁吸冷头, S-FDB轴承静音风扇"
        },
        "key_specs_summary": "360冷排, 压制i7-14700K满载功耗必备, 兼容LGA1700/AM5",
        "warranty_summary": "5年质保, 官方承诺漏液包赔整机硬件",
        "policy_id": "policy_cooler_standard",
        "cooling_watts": 300
    },

    # ---------- 笔记本电脑与数码终端 (Laptop & Mobile) ----------
    {
        "id": "prod_laptop_y9000p",
        "name": "联想 拯救者 Y9000P 2024 专业电竞游戏本",
        "category": "笔记本电脑",
        "brand": "联想 (Lenovo)",
        "price": 9999,
        "specs": {
            "cpu": "Intel i9-14900HX (24核32线程)",
            "gpu": "RTX 4060 8G (140W满血功耗)",
            "ram": "32GB DDR5 5600MHz",
            "ssd": "1TB PCIe 4.0 SSD",
            "screen": "16英寸 2.5K 240Hz 500nits 专业超竞屏"
        },
        "key_specs_summary": "i9-14900HX + 140W RTX4060, 预装正版Windows 11与Office家庭版",
        "warranty_summary": "整机2年质保, 支持联想全国售后网点及上门服务",
        "policy_id": "policy_laptop_standard"
    },
    {
        "id": "prod_laptop_macbook16",
        "name": "Apple MacBook Pro 16英寸 (M3 Max 芯片旗舰款)",
        "category": "笔记本电脑",
        "brand": "Apple",
        "price": 27999,
        "specs": {
            "soc": "Apple M3 Max (16核CPU/40核GPU)",
            "ram": "48GB 统一内存",
            "ssd": "1TB 高速固态",
            "screen": "16.2英寸 Liquid 视网膜 XDR (120Hz ProMotion)"
        },
        "key_specs_summary": "M3 Max芯片, 48G内存, XDR高刷屏, macOS系统",
        "warranty_summary": "整机1年, 主要部件2年全国联保, 可购买AppleCare+",
        "policy_id": "policy_apple_standard"
    },
    {
        "id": "prod_phone_mi14u",
        "name": "小米 14 Ultra 16GB+512GB 影像旗舰手机",
        "category": "智能手机",
        "brand": "小米 (Xiaomi)",
        "price": 6499,
        "specs": {
            "soc": "高通骁龙 8 Gen 3",
            "screen": "6.73英寸 2K OLED (1-120Hz LTPO)",
            "camera": "徕卡全焦段四摄 1英寸大底 LYT-900",
            "battery": "5300mAh / 90W有线 / 80W无线"
        },
        "key_specs_summary": "骁龙8Gen3, 徕卡一英寸大底四摄, 2K全等深微曲屏",
        "warranty_summary": "主机1年质保, 凭发票全国小米之家联保",
        "policy_id": "policy_phone_standard"
    }
]


# ==============================================================================
# 2. 售后合规政策库数据 (含合规判定条件、例外条款与法务质检红线)
# ==============================================================================
POLICIES: List[Dict[str, Any]] = [
    {
        "id": "policy_gpu_standard",
        "category": "独立显卡",
        "name": "3C电脑独立显卡品类退换货及质保规范",
        "warranty_months": 36,
        "seven_day_return": {
            "allowed": True,
            "condition": "必须保证商品完好，未拆封、防伪一次性封条完整、金手指无上机插拔痕迹且无通电痕迹。",
            "exclusions": [
                "防伪封签破损或已被拆开（通电或拆封后不可逆影响二次销售）",
                "显卡 PCIe 金手指有明显插拔划痕或金属挡板螺丝孔有安装咬合痕迹",
                "已上机通电测试运行（通电芯片寿命与损耗不可逆）",
                "用于高负荷挖矿、非家用计算导致核心结温过高氧化"
            ]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "签收次日起15日内，经品牌官方售后服务站出具《性能故障检测单》（确认无外力损坏但存在花屏、点不亮、啸叫超标），可免费更换同型号良品或新品。"
        },
        "rma_rules": {
            "personal_rma": "影驰、七彩虹、华硕ROG显卡均支持个人送保，消费者无需通过经销商，可直接在官网或微信公众号凭产品SN码报修寄修。",
            "void_conditions": [
                "私自拆解散热器或私换导热硅脂导致核心易碎贴破损",
                "私自刷写非官方认证的超频第三方 VBIOS",
                "因混用劣质第三方模组线或电源功率不足拉弧导致 12VHPWR 供电接口烧毁（属于人为外部原因拒保）",
                "PCB板物理弯折碎裂、液体泼溅腐蚀"
            ]
        }
    },
    {
        "id": "policy_laptop_standard",
        "category": "笔记本电脑",
        "name": "联想笔记本电脑整机售后三包及退换货合规规范",
        "warranty_months": 24,
        "seven_day_return": {
            "allowed": True,
            "condition": "主机未激活 Windows 操作系统与 Office 办公软件、机身及屏幕无划痕磨损、原厂包装及充电器完整无损。",
            "exclusions": [
                "已联网进入桌面激活 Windows 系统（完成OOBE向导即生成专属数字授权）",
                "已登录个人微软账户激活预装的 Office 个人/家庭版（Office激活属于虚拟数字资产变现，不可逆，法律明确不支持退货）",
                "私自加装SSD/内存导致原厂易碎标撕裂或内部主板划伤",
                "外壳A面划伤、屏幕有指纹或键盘打油"
            ]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "15日内出现非人为原因性能故障（如屏幕出现3个以上坏点、主板无法开机、开机风扇异响），出具官方检测报告免费更换整机。"
        },
        "rma_rules": {
            "personal_rma": "全国联想官方客户服务中心联保，主要部件（主板、CPU、屏幕、显卡）质保2年，内置电池与电源适配器质保1年。",
            "void_conditions": [
                "键盘进液、水杯打翻导致主板受潮（主板受潮指示贴变红）",
                "使用非原装未经认证的劣质 PD 充电宝反向高压击穿主板 Type-C 芯片"
            ]
        }
    },
    {
        "id": "policy_apple_standard",
        "category": "笔记本电脑",
        "name": "Apple 设备售后三包与退换货合规条款",
        "warranty_months": 12,
        "seven_day_return": {
            "allowed": True,
            "condition": "商品完好配件齐全，且必须通过系统设置抹掉全部内容和设置，并关闭“查找我的 Mac” (Find My) 及彻底解绑 Apple ID。",
            "exclusions": [
                "未退出 iCloud / 未关闭“查找”功能（设备处于防盗激活锁锁定状态，直接拒收）",
                "机身外壳存在凹陷、摔伤划痕",
                "激光雕刻定制铭文机型无质量问题不支持退换"
            ]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "出现国家三包规定内的性能故障，经 Apple Store 直营店 Genius Bar 或官方授权服务商 (AASP) 确认，15日内退换。"
        },
        "rma_rules": {
            "personal_rma": "可直接在 Apple 官网预约 Apple Store 或邮寄维修，国内主要部件享2年质保。",
            "void_conditions": ["机器内部液触指示器 (LCI) 变红变色", "非官方授权网点私拆改装"]
        }
    },
    {
        "id": "policy_cpu_standard",
        "category": "台式机处理器",
        "name": "盒装 CPU 处理器退换货与质保细则",
        "warranty_months": 36,
        "seven_day_return": {
            "allowed": True,
            "condition": "外包装一次性透明易撕封条完好，盒装序列号与内部防静电泡壳一致，未拆封、未涂抹硅脂、未上机。",
            "exclusions": [
                "外包装封条已切开或撕毁",
                "金属顶盖有散热器扣具压痕或涂抹过导热硅脂残留",
                "PCB 基板边缘有磕碰或电容掉件"
            ]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "15日内上机无法通过主板自检（排除主板 BIOS 固件过旧未更新支持问题），凭售后检测报告换新。"
        },
        "rma_rules": {
            "personal_rma": "Intel 与 AMD 盒装正品均支持凭 CPU 顶盖与包装盒序列号个人申请 RMA 寄修换新服务。",
            "void_conditions": ["加压超频导致核心击穿烧焦", "自行开盖更换液金 (Delid) 破坏原厂封装", "针脚弯折（针脚属于外观物理损坏范畴）"]
        }
    },
    {
        "id": "policy_psu_standard",
        "category": "机箱电源",
        "name": "机箱电源品类质保与线材安全合规政策",
        "warranty_months": 120,
        "seven_day_return": {
            "allowed": True,
            "condition": "包装塑封膜未拆，线材扎带未解绑，未安装螺丝，无通电痕迹。",
            "exclusions": ["已固定上机（螺丝孔有咬合划漆痕迹）", "模组线已插拔使用"]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "15日内出现通电跳闸、风扇异响、无 12V 供电输出，免费更换新品。"
        },
        "rma_rules": {
            "personal_rma": "海韵、振华全模组电源提供长达 10 年免费质保换新服务，支持个人送保。",
            "void_conditions": [
                "混用不同品牌/不同型号的第三方非原厂模组线导致电源与显卡/主板引脚反接烧毁（严重警告：各品牌模组接口线序不同，混用线烧毁一律拒保）",
                "私自拆解电源外壳破坏高压绝缘防拆贴"
            ]
        }
    },
    {
        "id": "policy_cooler_standard",
        "category": "散热器",
        "name": "一体式水冷散热器漏液整机硬件包赔政策",
        "warranty_months": 60,
        "seven_day_return": {
            "allowed": True,
            "condition": "未拆封未安装，冷头保护盖与原厂预涂硅脂完好，风扇未拧螺丝。",
            "exclusions": ["冷排鳍片倒刺变形", "预涂硅脂已被擦掉或有压痕"]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "15日内出现水泵空转不转、ARGB灯珠不亮、严重共振异响，免费换新。"
        },
        "rma_rules": {
            "personal_rma": "瓦尔基里等品牌提供 5 年质保，且官方提供漏液赔付保障。",
            "void_conditions": [
                "漏液理赔流程说明：发生漏液必须保持第一案发现场，严禁自行擦拭通电，连同受损的主板、显卡一同寄回品牌实验室定损，按原件折旧市场价直接赔付受损硬件。",
                "私自拽拉切割引热水管或拆解水泵腔体一律不予理赔"
            ]
        }
    },
    {
        "id": "policy_general_hardware",
        "category": "电脑配件通用",
        "name": "3C电脑配件（主板/内存）通用售后质保规范",
        "warranty_months": 36,
        "seven_day_return": {
            "allowed": True,
            "condition": "未拆封未上机，包装齐全，静电袋防撕标完整。",
            "exclusions": ["主板 CPU 插槽保护盖已取下且针脚有弯折倒针", "内存金手指有明显咬合划痕"]
        },
        "fifteen_day_exchange": {
            "allowed": True,
            "condition": "15日内经官方检测存在电气性能故障可换新。"
        },
        "rma_rules": {
            "personal_rma": "华硕、微星主板及海盗船内存均支持个人送保，主板注册后享首年以换代修。",
            "void_conditions": ["主板 PCB 划线断线", "针脚人为弯折", "进水受潮腐蚀"]
        }
    }
]


# ==============================================================================
# 3. 详细 Markdown 文档数据 (面向 Parent-Child 向量分块与全文回填)
# ==============================================================================
DOCS_CONTENT = {
    "gpu_after_sales_policy.md": """# 3C电脑独立显卡品类售后退换与保修细则

## 一、7天无理由退货合规标准
1. **退货门槛**：消费者依据《消费者权益保护法》享有7天无理由退货权利，但根据国家质检总局关于网络购买商品七日无理由退货暂行办法，计算机数码硬件类商品必须保证**商品完好且不影响二次销售**。
2. **显卡二次销售判定红线**：
   - **包装封签**：静电袋一次性防撕封贴破损、原厂塑封拆开即不可退货。
   - **金手指痕迹**：显卡 PCIe 4.0 金手指处只要有主板插槽划痕、氧化或安装划痕，即判定为已使用，不予退货。
   - **安装痕迹**：挡板螺丝固定孔有金属扭力咬合划漆痕迹、散热鳍片变形。
   - **通电判定**：只要上机通电，不管使用时间长短（即使仅通电1分钟），均不属于7天无理由退货范畴！
3. **退货申请流程**：用户提交退货工单 -> 平台质检仓收货验机 -> 高清显微检查金手指与防拆标 -> 质检合格系统自动退款（质检不合格顺丰到付原件退回并附质检报告）。

## 二、15天质量问题换货标准
1. **支持换货情形**：
   - 显卡上机无显示输出（点不亮），排除电源与主板兼容性问题后复现故障。
   - 3DMark压力测试或运行游戏出现规律性花屏、雪花纹、掉驱动（驱动报 Code 43 错误）。
   - 风扇轴承异响或满载啸叫声经分贝仪在 30cm 处测得持续超过 48dB。
2. **检测与凭证**：必须由品牌官方售后或平台合作服务商出具检测报告单，由售后系统发起免费同款换新。

## 三、三年有限质保保修细则 (RMA)
1. **个人送保政策**：影驰、七彩虹、华硕 ROG、微星显卡均支持**个人送保**。消费者可直接关注品牌官方微信公众号或在官网提交工单，凭借产品背面 SN 序列号申请寄修，无需经过购买店铺或出示初次发票。
2. **非保与免责条款（拒保红线）**：
   - 个人拆卸原装散热器、撕毁核心防拆易碎贴、更换非原厂硅脂。
   - 刷入非官方授权的第三方高功耗 VBIOS 导致芯片击穿。
   - **线材与接口烧毁**：使用杂牌劣质电源、混用不同品牌模组线或未完全插紧 12VHPWR 接口，导致瞬态尖峰拉弧烧毁接口引脚，经品牌工程部金相鉴定为外部电气/接触电阻不良导致的，属于人为损坏拒保！
   - 商业化高负荷矿场挖矿使用（散热鳍片严重氧化、PCB板油化发黄）。
""",

    "laptop_after_sales_policy.md": """# 笔记本电脑整机售后三包及退换货合规规范

## 一、7天无理由退货核心关键点（防退货纠纷必读）
1. **系统与软件激活认定（法务红线）**：
   - 笔记本电脑出厂预装的正版 Windows 操作系统与 Office 办公套件属于具有知识产权的数字化商品。
   - **重要红线**：一旦开机联网并完成 Windows 首次开机向导（OOBE），Windows 系统即向微软服务器完成数字权利许可绑定；若进一步登录个人微软账号激活了 Office 预装家庭和学生版，**Office 的软件授权已被永久兑现为个人资产，根据平台与消法规定，视为商品价值严重贬损，绝对不再支持7天无理由退换！**
2. **外观与包装要求**：
   - 原厂封条、防撕贴纸需完好，机身 A/C/D 面不能有划伤、掌托不可有打油痕迹。
   - 屏幕表面防反射涂层无划痕、指纹或键盘压痕。
   - 附赠的原厂电源适配器、电源线、保修卡、说明书缺一不可。

## 二、15天性能故障换货与退货
1. **屏幕坏点国家标准**：依据国家笔记本液晶显示器三包通用国家标准，屏幕正中央有效视线区域内存在任何1个亮点，或全屏累计存在3个以上坏点（黑点/色点），确认为性能故障，15天内免费换机。
2. **硬件不可用故障**：
   - 电池无法充放电、电源接口接触不良。
   - 触控板失灵、内置键盘个别按键无反应。
   - 经常性死机重启、蓝屏硬件代码报错。

## 三、保修条款与整机服务范围
1. **保修时长**：
   - 主板、CPU、显卡核心、内存、硬盘、液晶屏：享受 2 年免费原厂质保。
   - 键盘、触控板、接口小板、内置电池：享受 1 年免费质保。
2. **保外维修认定**：
   - 键盘或内部泼溅水、咖啡、饮料（主板受潮指示试纸变红）。
   - 私自开盖加装内存或固态硬盘时划伤主板线路、撞掉贴片电容。
   - 屏幕受外力挤压造成的内屏液晶漏液或外屏玻璃碎裂。
""",

    "smartphone_and_devices_policy.md": """# 智能手机与数码外设品类售后合规指南

## 一、智能手机7天退货细则
1. **无理由退货基本原则**：
   - 手机支持7天无理由退换，但买家必须确保设备已经**完全注销个人账号**（如 Apple ID、小米账号、华为账号等）并关闭“查找我的设备”防盗功能。
   - 若退回时设备带有锁屏密码或处于防盗激活锁状态，质检仓将直接拒收并原件退回。
2. **使用痕迹界定**：
   - 累计通话时长不可超过 30 分钟。
   - 屏幕、中框、摄像头镜头玻璃不可有任何肉眼可见划痕、凹坑或磕碰。
   - 恢复出厂设置，无私人数据、自装应用残留。

## 二、常见硬件故障诊断排查指南
1. **开机黑屏/不通电排查**：
   - 第一步：检查电源线与电源插座是否供电正常。
   - 第二步：长按电源开关键 15 秒以上释放主板残留静电（静电保护会导致部分主板假死）。
   - 第三步：拔掉除键盘鼠标外的所有外接 USB/雷电拓展设备再尝试开机。
2. **显卡花屏/掉驱动排查**：
   - 检查电源额定功率是否达到显卡推荐功耗（如 RTX 4070 建议 650W 以上，4080S 建议 850W 以上，4090 建议 1000W 以上）。
   - 使用 DDU (Display Driver Uninstaller) 工具在安全模式下彻底卸载现有显卡驱动，重新安装 NVIDIA 官网 WHQL 认证稳定版驱动。
""",

    "pc_diy_hardware_compatibility_guide.md": """# DIY 台式电脑跨配件兼容性搭配与避坑完全指南

## 一、CPU 与主板接口插槽兼容性 (Socket Matching)
1. **Intel 平台**：
   - **LGA1700 插槽**：兼容 Intel 12代、13代、14代酷睿处理器（如 i7-14700K、i5-13400F、i9-14900K）。搭配的主板芯片组包括 B760、Z790、B660、Z690。
   - **注意**：部分旧批次 B760/Z690 主板点亮 14 代 CPU 前需先升级 BIOS 固件。
2. **AMD 平台**：
   - **AM5 插槽**：兼容 AMD 锐龙 7000、8000、9000 系列处理器（如 Ryzen 7 7800X3D、Ryzen 9 7950X）。搭配的主板为 B650、X670、B650E、X870。
   - **重要约束**：AM5 主板**仅支持 DDR5 内存**，彻底淘汰了 DDR4 内存；而 Intel LGA1700 主板在市场上分为 DDR4 版和 DDR5 版，购买时不可混淆。

## 二、显卡功耗与机箱电源搭配公式 (Power Calculation)
1. **整机电源功率经验公式**：
   - `额定功率 >= (CPU 满载功耗 + GPU 满载功耗) * 1.33 (安全冗余系数值) + 其他配件(主板/硬盘/风扇约60W)`
2. **常见显卡推荐电源配置表**：
   - **RTX 4070 (TDP 200W)**：建议额定功率 **650W** 及以上金牌电源。
   - **RTX 4080 SUPER (TDP 320W)**：搭配 i7/R7 平台，建议额定功率 **850W** 及以上 ATX 3.0 电源。
   - **RTX 4090 (TDP 450W)**：瞬态峰值功耗可能突破 600W，必须配置 **1000W** 及以上具备原生 PCIe 5.0 12VHPWR 接口的优质电源。
3. **电源模组线混用禁忌（极其关键）**：
   - 全模组电源的线材**绝对不可在不同品牌或不同系列间混用**！不同厂商（如海韵 vs 振华 vs 海盗船）模组接口定义完全不同，混用线会导致 12V 与地线短路反接，直接烧毁主板与显卡供电！

## 三、显卡尺寸与机箱/散热空间兼容性
1. **显卡限长**：
   - 影驰 RTX 4070 金属大师长度 311mm，主流 M-ATX 机箱均可容纳。
   - 华硕 ROG RTX 4090 长度达 357mm，厚度占 3.5 槽，必须选择显卡限长在 380mm 以上的中塔或全塔机箱，且需检查水冷排是否前置占用空间。
2. **散热器搭配原则**：
   - i7-14700K 满载功耗高达 253W，必须选配 360mm 一体式水冷散热器。
   - AMD 7800X3D 游戏满载功耗仅 80W 左右，利民 PA120 等优质双塔风冷即可压制。
""",

    "after_sales_warranty_and_rma_guide.md": """# 3C数码硬件个人送保 (RMA) 与烧毁拒保合规实操指南

## 一、什么是“个人送保”？
传统售后要求消费者必须通过原购买商家（店铺）或提供最初纸质发票才能维修。但如果店铺倒闭或二手转转闲鱼购买，将导致无法保修。
目前一线 3C 厂商（如华硕、微星、七彩虹、影驰、海韵、振华、Intel、AMD）均推行**个人送保**政策：
1. **申请流程**：无需联系卖家，直接在品牌官网售后页面或微信公众号提交保修申请。
2. **凭证要求**：只要产品背面的条形码/SN 码清晰可辨、防拆标签未撕毁，系统即可通过 SN 码自动查询出厂日期并提供全国联保或寄修服务。

## 二、常见拒保争议与合规判定要点
1. **金手指划痕争议**：
   - 很多用户将使用过的显卡包装好申请 7天无理由退货。
   - 质检仓使用工业放大镜检测显卡 PCIe 金手指，一旦发现金属镀金层有插拔划痕，即出具质检报告驳回退货退款。
2. **接口烧毁判定（12VHPWR 接口）**：
   - RTX 40 系显卡 16-pin 接口如果在插头未插到底、留有缝隙时通电，高接触电阻会导致接口高温熔化塑料。
   - 官方售后实验室检测结论若为“未完全插入导致接触不良发热碳化”或“使用非原厂转接线线序反接”，将判定为人为过失损坏，不属于免费质保范围。
3. **水冷散热器漏液包赔流程**：
   - 发现漏液时，切勿开机通电，切勿自行清理擦干！
   - 拍摄现场视频与照片，联系散热器品牌客服申请“漏液上门取件/寄送实验室全套定损”。
   - 厂家确认因水冷管或冷头质量缺陷导致漏液后，会对受损的主板、显卡、内存按出险当日市场折旧价赔付现金或更换同等规格硬件。
"""
}


# ==============================================================================
# 4. 生成器执行函数
# ==============================================================================

def generate_raw_json():
    """生成结构化商品与政策 JSON 文件 (raw/)"""
    products_path = RAW_DIR / "products.json"
    policies_path = RAW_DIR / "policies.json"

    with open(products_path, "w", encoding="utf-8") as f:
        json.dump(PRODUCTS, f, ensure_ascii=False, indent=2)
    print(f"[OK] 生成结构化商品数据 ({len(PRODUCTS)} 项) -> {products_path}")

    with open(policies_path, "w", encoding="utf-8") as f:
        json.dump(POLICIES, f, ensure_ascii=False, indent=2)
    print(f"[OK] 生成结构化政策数据 ({len(POLICIES)} 项) -> {policies_path}")


def generate_docs():
    """生成非结构化 Markdown 文档 (docs/)，面向 Milvus 父子分块检索"""
    for filename, content in DOCS_CONTENT.items():
        doc_path = DOCS_DIR / filename
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(content.strip() + "\n")
        print(f"[OK] 生成 RAG 语料文档 -> {doc_path}")


def generate_graph_csvs():
    """
    生成 Neo4j 批量导入所用的 CSV 数据文件 (cypher/nodes.csv 和 relationships.csv)
    包含：Product, Category, Brand, SpecItem, PolicyRule, Condition 六大实体与多跳拓扑边。
    """
    nodes_csv = CYPHER_DIR / "nodes.csv"
    rels_csv = CYPHER_DIR / "relationships.csv"

    nodes: List[Dict[str, Any]] = []
    relationships: List[Dict[str, Any]] = []

    # 1. 类别节点 (Category)
    categories = sorted(list({p["category"] for p in PRODUCTS}))
    for cat in categories:
        nodes.append({
            "nodeId": f"cat_{cat}",
            "name": cat,
            ":LABEL": "Category",
            "category": cat,
            "brand": "",
            "price": 0,
            "keySpecs": f"{cat}品类",
            "warrantySummary": ""
        })

    # 2. 品牌节点 (Brand)
    brands = sorted(list({p["brand"].split("/")[0].strip() for p in PRODUCTS}))
    for b in brands:
        nodes.append({
            "nodeId": f"brand_{b}",
            "name": b,
            ":LABEL": "Brand",
            "category": "",
            "brand": b,
            "price": 0,
            "keySpecs": f"{b}品牌",
            "warrantySummary": ""
        })

    # 3. 规格实体节点 (SpecItem)
    specs_pool = [
        {"id": "spec_socket_lga1700", "name": "LGA1700插槽", "type": "CPU插槽"},
        {"id": "spec_socket_am5", "name": "AM5插槽", "type": "CPU插槽"},
        {"id": "spec_ram_ddr5", "name": "DDR5内存", "type": "内存代数"},
        {"id": "spec_ram_ddr4", "name": "DDR4内存", "type": "内存代数"},
        {"id": "spec_power_650w", "name": "额定650W供电", "type": "功耗需求"},
        {"id": "spec_power_850w", "name": "额定850W供电", "type": "功耗需求"},
        {"id": "spec_power_1000w", "name": "额定1000W供电", "type": "功耗需求"},
        {"id": "spec_pcie_5", "name": "PCIe 5.0接口", "type": "扩展插槽"},
        {"id": "spec_pcie_4", "name": "PCIe 4.0接口", "type": "扩展插槽"},
    ]
    for s in specs_pool:
        nodes.append({
            "nodeId": s["id"],
            "name": s["name"],
            ":LABEL": "SpecItem",
            "category": s["type"],
            "brand": "",
            "price": 0,
            "keySpecs": s["type"],
            "warrantySummary": ""
        })

    # 4. 政策条款节点 (PolicyRule)
    for pol in POLICIES:
        nodes.append({
            "nodeId": pol["id"],
            "name": pol["name"],
            ":LABEL": "PolicyRule",
            "category": pol["category"],
            "brand": "",
            "price": 0,
            "keySpecs": f"质保{pol['warranty_months']}个月",
            "warrantySummary": f"7天退货支持: {pol['seven_day_return']['allowed']}"
        })

    # 5. 合规判定条件节点 (Condition)
    conditions = [
        {"id": "cond_unopened", "name": "未拆封且原厂防伪封条完好", "impact": "支持7天退货"},
        {"id": "cond_goldfinger_scratch", "name": "金手指有插拔划痕或金属咬合印", "impact": "影响二次销售拒退货"},
        {"id": "cond_powered_on", "name": "已上机通电测试运行", "impact": "芯片损耗不可逆拒退货"},
        {"id": "cond_act_os_office", "name": "已激活Windows系统与预装Office", "impact": "虚拟资产兑现严禁无理由退货"},
        {"id": "cond_cable_burn", "name": "混用第三方模组线导致接口引脚烧毁", "impact": "非原厂线序导致外部短路拒保"},
        {"id": "cond_cooler_leak", "name": "水冷管/冷头原厂缺陷导致漏液", "impact": "官方实验室定损按折旧包赔全机受损硬件"},
        {"id": "cond_personal_rma", "name": "凭机身SN条码无发票个人送保", "impact": "支持直接寄修售后"}
    ]
    for c in conditions:
        nodes.append({
            "nodeId": c["id"],
            "name": c["name"],
            ":LABEL": "Condition",
            "category": "合规质检规则",
            "brand": "",
            "price": 0,
            "keySpecs": c["impact"],
            "warrantySummary": ""
        })

    # 6. 商品节点 (Product) 与 关系边连接 (Relationships)
    for p in PRODUCTS:
        nodes.append({
            "nodeId": p["id"],
            "name": p["name"],
            ":LABEL": "Product",
            "category": p["category"],
            "brand": p["brand"].split("/")[0].strip(),
            "price": p["price"],
            "keySpecs": p["key_specs_summary"],
            "warrantySummary": p["warranty_summary"]
        })

        # 关系：Product -> Category
        relationships.append({
            ":START_ID": p["id"],
            ":END_ID": f"cat_{p['category']}",
            ":TYPE": "BELONGS_TO_CATEGORY",
            "note": "品类归属"
        })

        # 关系：Product -> Brand
        brand_name = p["brand"].split("/")[0].strip()
        relationships.append({
            ":START_ID": p["id"],
            ":END_ID": f"brand_{brand_name}",
            ":TYPE": "MADE_BY",
            "note": "品牌归属"
        })

        # 关系：Product -> PolicyRule (政策外键)
        if "policy_id" in p:
            relationships.append({
                ":START_ID": p["id"],
                ":END_ID": p["policy_id"],
                ":TYPE": "GOVERNED_BY",
                "note": "适用售后条款"
            })

    # 7. 规格关联与配件兼容关系边 (Compatibility & Specs)
    # CPU 插槽关联
    relationships.append({":START_ID": "prod_cpu_14700k", ":END_ID": "spec_socket_lga1700", ":TYPE": "HAS_SPEC", "note": "需要LGA1700插槽"})
    relationships.append({":START_ID": "prod_cpu_7800x3d", ":END_ID": "spec_socket_am5", ":TYPE": "HAS_SPEC", "note": "需要AM5插槽"})
    # 主板插槽支持
    relationships.append({":START_ID": "prod_mb_b760m", ":END_ID": "spec_socket_lga1700", ":TYPE": "HAS_SPEC", "note": "支持LGA1700插槽"})
    relationships.append({":START_ID": "prod_mb_b650m", ":END_ID": "spec_socket_am5", ":TYPE": "HAS_SPEC", "note": "支持AM5插槽"})
    # 内存代数支持
    relationships.append({":START_ID": "prod_mb_b760m", ":END_ID": "spec_ram_ddr5", ":TYPE": "HAS_SPEC", "note": "支持DDR5内存"})
    relationships.append({":START_ID": "prod_mb_b650m", ":END_ID": "spec_ram_ddr5", ":TYPE": "HAS_SPEC", "note": "支持DDR5内存"})
    relationships.append({":START_ID": "prod_ram_ddr5_6000", ":END_ID": "spec_ram_ddr5", ":TYPE": "HAS_SPEC", "note": "DDR5规格"})

    # 跨硬件兼容多跳拓扑边 (COMPATIBLE_WITH)
    relationships.append({":START_ID": "prod_cpu_14700k", ":END_ID": "prod_mb_b760m", ":TYPE": "COMPATIBLE_WITH", "note": "同为LGA1700架构完美兼容"})
    relationships.append({":START_ID": "prod_cpu_7800x3d", ":END_ID": "prod_mb_b650m", ":TYPE": "COMPATIBLE_WITH", "note": "同为AM5架构完美兼容"})
    relationships.append({":START_ID": "prod_cpu_14700k", ":END_ID": "prod_cooler_360", ":TYPE": "COMPATIBLE_WITH", "note": "253W功耗建议搭配360水冷"})
    relationships.append({":START_ID": "prod_mb_b760m", ":END_ID": "prod_ram_ddr5_6000", ":TYPE": "COMPATIBLE_WITH", "note": "支持一键XMP开启6000MHz"})

    # 显卡供电需求边 (REQUIRES_POWER)
    relationships.append({":START_ID": "prod_gpu_4070", ":END_ID": "prod_psu_650w", ":TYPE": "REQUIRES_POWER", "note": "额定功耗推荐650W"})
    relationships.append({":START_ID": "prod_gpu_4080s", ":END_ID": "prod_psu_850w", ":TYPE": "REQUIRES_POWER", "note": "额定功耗推荐850W ATX3.0"})
    relationships.append({":START_ID": "prod_gpu_4090", ":END_ID": "prod_psu_1000w", ":TYPE": "REQUIRES_POWER", "note": "瞬态峰值高建议1000W原生接口"})

    # 政策与条件边 (Policy -> Condition)
    # 显卡政策
    relationships.append({":START_ID": "policy_gpu_standard", ":END_ID": "cond_unopened", ":TYPE": "REQUIRES_CONDITION", "note": "7天无理由退货必须未拆封"})
    relationships.append({":START_ID": "policy_gpu_standard", ":END_ID": "cond_powered_on", ":TYPE": "EXCLUDES_CONDITION", "note": "通电上机直接不可退货"})
    relationships.append({":START_ID": "policy_gpu_standard", ":END_ID": "cond_goldfinger_scratch", ":TYPE": "EXCLUDES_CONDITION", "note": "有划痕不予退货"})
    relationships.append({":START_ID": "policy_gpu_standard", ":END_ID": "cond_personal_rma", ":TYPE": "PROVIDES_SERVICE", "note": "支持个人送保"})
    # 笔记本政策
    relationships.append({":START_ID": "policy_laptop_standard", ":END_ID": "cond_unopened", ":TYPE": "REQUIRES_CONDITION", "note": "未拆封支持退货"})
    relationships.append({":START_ID": "policy_laptop_standard", ":END_ID": "cond_act_os_office", ":TYPE": "EXCLUDES_CONDITION", "note": "激活系统或Office严禁退货"})
    # 电源与散热器政策
    relationships.append({":START_ID": "policy_psu_standard", ":END_ID": "cond_cable_burn", ":TYPE": "EXCLUDES_CONDITION", "note": "混用线材烧毁拒保"})
    relationships.append({":START_ID": "policy_cooler_standard", ":END_ID": "cond_cooler_leak", ":TYPE": "PROVIDES_SERVICE", "note": "原厂缺陷漏液包赔硬件"})

    # 写入 nodes.csv
    with open(nodes_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["nodeId", "name", ":LABEL", "category", "brand", "price", "keySpecs", "warrantySummary"])
        writer.writeheader()
        writer.writerows(nodes)
    print(f"[OK] 生成 Neo4j 实体节点 CSV ({len(nodes)} 个节点) -> {nodes_csv}")

    # 写入 relationships.csv
    with open(rels_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[":START_ID", ":END_ID", ":TYPE", "note"])
        writer.writeheader()
        writer.writerows(relationships)
    print(f"[OK] 生成 Neo4j 拓扑关系边 CSV ({len(relationships)} 条边) -> {rels_csv}")


def generate_cypher_scripts():
    """生成 Neo4j 初始化约束脚本 init_schema.cypher 与批量导入脚本 neo4j_import.cypher"""
    # 1. 模式初始化脚本 (Constraints & Fulltext Indexes)
    init_schema_path = CYPHER_DIR / "init_schema.cypher"
    init_schema_content = """// ==============================================================
// 3C Digital Hardware & Compliance Knowledge Graph Schema
// Neo4j 5.x 约束、全文索引与初始架构定义
// ==============================================================

// 1. 唯一性约束 (Uniqueness Constraints)
CREATE CONSTRAINT unique_product_id IF NOT EXISTS FOR (p:Product) REQUIRE p.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_category_id IF NOT EXISTS FOR (c:Category) REQUIRE c.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_brand_id IF NOT EXISTS FOR (b:Brand) REQUIRE b.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_spec_id IF NOT EXISTS FOR (s:SpecItem) REQUIRE s.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_policy_id IF NOT EXISTS FOR (pol:PolicyRule) REQUIRE pol.nodeId IS UNIQUE;
CREATE CONSTRAINT unique_condition_id IF NOT EXISTS FOR (con:Condition) REQUIRE con.nodeId IS UNIQUE;

// 2. 全文检索索引 (Fulltext Indexes) - 用于混合图谱检索中通过关键词快速定位种子实体节点
CREATE FULLTEXT INDEX product_fulltext_index IF NOT EXISTS 
FOR (n:Product|SpecItem|PolicyRule) 
ON EACH [n.name, n.keySpecs, n.warrantySummary];
"""
    with open(init_schema_path, "w", encoding="utf-8") as f:
        f.write(init_schema_content.strip() + "\n")
    print(f"[OK] 生成 Neo4j Schema 约束与全文索引脚本 -> {init_schema_path}")

    # 2. 批量导入脚本 (LOAD CSV)
    import_cypher_path = CYPHER_DIR / "neo4j_import.cypher"
    import_cypher_content = """// ==============================================================
// Neo4j 批量导入脚本 (LOAD CSV)
// 通过挂载的 /import 目录高效导入 nodes.csv 与 relationships.csv
// ==============================================================

// 1. 批量创建节点 (按标签分类加载)
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
CALL apoc.merge.node(
    [row[':LABEL']], 
    {nodeId: row.nodeId}, 
    {
        name: row.name, 
        category: row.category, 
        brand: row.brand, 
        price: toInteger(row.price), 
        keySpecs: row.keySpecs, 
        warrantySummary: row.warrantySummary
    }
) YIELD node
RETURN count(node) AS imported_nodes_count;

// 2. 批量创建拓扑关系边
LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (from {nodeId: row[':START_ID']})
MATCH (to {nodeId: row[':END_ID']})
CALL apoc.create.relationship(from, row[':TYPE'], {note: row.note}, to) YIELD rel
RETURN count(rel) AS imported_relationships_count;
"""
    with open(import_cypher_path, "w", encoding="utf-8") as f:
        f.write(import_cypher_content.strip() + "\n")
    print(f"[OK] 生成 Neo4j 批量导入脚本 -> {import_cypher_path}")


def main():
    """Step 1 主执行入口：生成全部种子数据与图谱导入工程物料"""
    print("================================================================================")
    print(">>> 正在执行 Step 1：生成 3C 数码硬件与售后合规双轨种子数据集与图谱物料...")
    print("================================================================================")
    generate_raw_json()
    generate_docs()
    generate_graph_csvs()
    generate_cypher_scripts()
    print("================================================================================")
    print(">>> Step 1 数据生成全部完成！")
    print("================================================================================")


if __name__ == "__main__":
    main()
