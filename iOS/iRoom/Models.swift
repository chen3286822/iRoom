import Foundation

struct Point: Codable, Equatable {
    var x: Double
    var z: Double
}

// 米，Y 向上；yaw 为绕 Y 轴的右手旋转（弧度）。pose 表示包围盒中心。
struct Pose: Codable, Equatable {
    var x: Double
    var y: Double
    var z: Double
    var yaw: Double
}

struct Size3: Codable, Equatable {
    var width: Double
    var height: Double
    var depth: Double
}

struct Surface: Codable, Identifiable, Equatable {
    var id: String
    var kind: String
    var size: Size3
    var pose: Pose
    var texture: String?
}

struct Item: Codable, Identifiable, Equatable {
    var id = UUID().uuidString
    var name: String
    var aliases: [String] = []
    var confidence: Double?
    var confirmedAt: String?
    var photo: String?
}

struct Compartment: Codable, Identifiable, Equatable {
    var id = UUID().uuidString
    var name: String
    var items: [Item] = []
}

struct SurfaceMaterial: Codable, Equatable {
    var material: String
    var tint: String?
}

struct RoomAppearance: Codable, Equatable {
    var floor: SurfaceMaterial?
    var wall: SurfaceMaterial?
    var ceiling: SurfaceMaterial?
    var source: String?
    var updatedAt: String?
}

struct Furniture: Codable, Identifiable, Equatable {
    var id: String
    var name: String
    var category: String
    var size: Size3
    var pose: Pose
    var movable = true
    var aliases: [String] = []
    var attributes: [String] = []
    var sampleAsset: String?
    var sampleYaw: Double?
    var asset: String?
    var assetYaw: Double?
    var model: String?
    var generatedModel: String?
    var generatedUsdz: String?
    var photo: String?
    var frontTexture: String?
    var containers: [Compartment] = []
}

struct SampleDecor: Codable, Equatable {
    var asset: String
    var x, y, z, scale: Float
}

struct Room: Codable, Identifiable, Equatable {
    var id: String
    var name: String
    var group: String
    var sampleSpawn: Point?
    var sampleTarget: Point?
    var sampleDecor: [SampleDecor]?
    var polygon: [Point]
    var surfaces: [Surface]
    var furniture: [Furniture]
    var usdz: String?
    var raw: String?
    var structure: String?
    var frames: String?
    var splat: String?
    var appearance: RoomAppearance?
    var floorAO: String?
    var floorTexture: String?
    var updatedAt: String? = nil
    var splatUpdatedAt: String? = nil
}

struct Layout: Codable, Identifiable {
    var id: String
    var roomId: String
    var title: String
    var poses: [String: Pose]
    var archived: Bool
    var applied: Bool
}

struct HomeState: Codable {
    var revision: Int
    var home: String
    var floor: String
    var rooms: [Room]
    var layouts: [Layout]
    var ai: Bool
    var provider: String?
    var gen3d: Bool?
    var gen3dProvider: String?
    var isExample: Bool?
    var nodeId: String? = nil
    var nodeName: String? = nil
    var role: String? = nil
    var deletedRooms: [String: String]? = nil
}

struct Hit: Codable, Identifiable {
    var id: String
    var path: String
    var roomId: String
    var furnitureId: String
}
