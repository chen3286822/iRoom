# iRoom 局域网 API v1

个人单户、单层，Swift 与 JSON 字段见 `iOS/iRoom/Models.swift`，可选字段允许省略。所有 ID 为 1–80 个英文字母、数字、下划线或短横线，坐标米，yaw 绕 Y 右手弧度（x'=x cos+z sin, z'=-x sin+z cos），尺寸 width/depth 沿局部 x/z，门窗宽沿局部 x，surface.kind = wall / door / opening / window。polygon 是按边界顺序的 x,z 顶点。相同 group 的房间在同一坐标系中；不同 group 禁止直接叠放。raw、usdz、structure 为原始扫描附件，model 为家具实拍重建 USDZ，photo 为 JPEG，值都是媒体 ID。当前布局以 JSON 为准。

静态网页 `/`，所有 `/api/` 要求 `Authorization: Bearer <配对码>`。错误 JSON `{error:消息}`。POST 默认 JSON，除媒体、AI 外必须传当前 `revision`（不匹配返回 409，刷新再编辑），成功直接返回最新 State。

- 示例房间的 `sampleSpawn` 和 `sampleTarget` 是漫游起点与朝向目标，均为米制 x/z 坐标。示例家具的 `sampleAsset` 是本地 GLB 和 USDZ 的文件名主干，`sampleYaw` 为模型装入包围盒前绕 Y 轴旋转的弧度。示例房间的 `sampleDecor` 数组记录装饰模型的 `asset`、世界坐标 `x/y/z` 和统一缩放比例 `scale`。以上字段均可省略，不占用实拍媒体 ID。
- `GET /api/state` → State；`GET /api/example` → 内置 7 房间典型家庭只读示例 State（含 `isExample:true`，不写入数据库）；`GET /api/search?q=护照在哪`（可选 `&example=1` 搜索示例家庭）→ `{hits:[Hit]}`。
- `POST /api/media?ext=usdz|json|jpg|png|glb` 原始文件 → `{id}`；`GET /api/media/{id}` → 原始文件。
- `POST /api/rooms` `{revision,rooms:[Room]}` 只新增单次扫描（包括连续扫描）；`POST /api/room` `{revision,room:Room}` 更新单个房间的名字、外观材质、家具名字/别名/属性/可移动/照片/模型/模型库资产、容器与库存（整份提交，几何不可改）。新增或修改物品时服务器写入 confirmedAt。`POST /api/delete` `{revision,roomId}` 删除房间和相关布局。
- 房间 frames 仅指向 [RGB-D v2 ZIP](docs/reconstruction/capture.md)。不接受独立 JSON 关键帧清单。
- `POST /api/enhance` `{revision,roomId,consent:false}` 路线 A 照片级美化：自动为未建模家具匹配随包高清模型库（`asset`）、从上传的 ARKit 关键帧（`frames`）投影裁剪家具参考照（`photo`）、采样或（在 `consent:true` 且配置 AI 时）识别墙地 PBR 材质与色调（`appearance`），并为任意多边形房间烘焙地面接触阴影贴图（`floorAO` PNG）。
- `POST /api/generate3d` `{revision,roomId,furnitureId,photo?,consent:true}` 将单张家具参考照发送给可选外部图生 3D 服务（`IROOM_3D_BASE`、`IROOM_3D_KEY`、`IROOM_3D_MODEL`，兼容 TRELLIS.2 / Hunyuan3D HTTP 接口），返回 GLB 写入 `furniture.generatedModel`。
- `POST /api/recognize` `{photo,kind:"furniture"|"items",consent:true}` → `{candidates:[{name,aliases:[字符串],attributes:[字符串],confidence:0..1}]}`；仅明确授权单张照片时调用外部服务，用户勾选修改后才提交 `/api/room`。
- `POST /api/suggest` `{revision,roomId,goal,consent:false}` 规则生成 1–3 个布局；可选 consent=true 允许模型根据目标和候选摘要排序。`POST /api/layout` `{revision,roomId,title,poses:{家具ID:Pose}}` 保存手调方案。poses 仅含变化项，预览覆盖当前位姿。
- `POST /api/apply` 或 `/api/archive` `{revision,layoutId}`，应用前重新校验，保留历史。`POST /api/stitch` `{revision,baseId,otherId,consent:true}` 使用 AI 选择两个不同组房间间的连接口并将 other 所在组整体变换到 base 组。授权仅包括匹配所需场景摘要，不发照片。
- `POST /api/split` `{revision,roomId,a:{x,z},b:{x,z},nameA,nameB}` 按 2D 切分线段将单个房间拆分为同组的两个房间（自动归属家具、切分跨线墙体并保留切分线上的门洞），同时归档原房间已有布局方案。
- `POST /api/compose` `{revision,baseId,otherId,offset:{x,z,yaw}}` 或 `{revision,baseId,otherId,basePortalId,otherPortalId}` 无需 AI，通过自由位姿变换（`p'=(x,z)+rotate(p,yaw)`）或指定门洞面对面贴合将 `other` 所在扫描组并入 `base` 所在组并对齐楼面高度；校验两组不重叠，归档 `other` 组已有布局方案。
- `POST /api/detach` `{revision,roomId}` 将单个房间从当前多房间扫描组移出为独立扫描组，便于重新拼合调整位置。

