-- Human demonstration recorder. Load alongside bridge.lua in Lua Console.
-- Records full game images; for this VS session the human view is the top half.
local root = "C:/Users/hoho2/PycharmProjects/Mariokart"
local directory = root .. "/recordings/"
local stop_path = root .. "/runtime/recording-stop.txt"
local interval = 6
local max_frames = 18000
local session = os.date("%Y%m%d_%H%M%S")
local suffix = 0
local function exists(path)
    local f = io.open(path, "rb")
    if not f then return false end
    f:close()
    return true
end
while exists(directory .. session .. "_inputs.csv") do
    suffix = suffix + 1
    session = os.date("%Y%m%d_%H%M%S") .. "_" .. suffix
end
local file, message = io.open(directory .. session .. "_inputs.csv", "w")
assert(file, "Cannot open recordings directory: " .. tostring(message))
assert(file:write("step,frame,image,stick_x,stick_y,a,b,z,r,l,start,input_polled\n"))
assert(file:flush())
local running = false
local finished = false
local step = 0
local sampled = {}
local polled = false
local function finish(reason)
    if finished then return end
    finished = true
    running = false
    if file then file:flush(); file:close(); file = nil end
    console.log("REC STOP: " .. reason .. "; frames=" .. step .. "; session=" .. session)
end
local function bit(value) return value == true and 1 or 0 end
local function capture()
    local name = string.format("%s_%06d.png", session, step)
    client.screenshot(directory .. name)
    assert(exists(directory .. name), "Screenshot was not written: " .. name)
    return name
end
event.onexit(function() finish("script stopped") end, "MK64 recorder cleanup")
event.onloadstate(function() finish("savestate loaded; start a new recording") end, "MK64 recorder discontinuity")
event.onframestart(function()
    sampled = joypad.get(1)
    polled = false
end, "MK64 recorder input start")
event.oninputpoll(function()
    sampled = joypad.get(1)
    polled = true
end, "MK64 recorder input poll")
event.onframeend(function()
    if finished then return end
    local ok, err = pcall(function()
        if exists(stop_path) then finish("stop requested"); return end
        if not running then
            if sampled.A ~= true then return end
            running = true
            console.log("REC START: " .. session .. " (human P1; full images, VS top-half view)")
        end
        local frame = emu.framecount()
        local image_name = ""
        if step % interval == 0 then image_name = capture() end
        assert(file:write(string.format("%d,%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d\n",
            step, frame, image_name, tostring(sampled["X Axis"] or 0), tostring(sampled["Y Axis"] or 0),
            bit(sampled.A), bit(sampled.B), bit(sampled.Z), bit(sampled.R), bit(sampled.L), bit(sampled.Start), bit(polled))))
        if step % interval == 0 then assert(file:flush()) end
        step = step + 1
        if step % 600 == 0 then console.log("REC: " .. step .. " frames saved") end
        if step >= max_frames then finish("frame limit reached") end
    end)
    if not ok then finish("ERROR: " .. tostring(err)) end
end, "MK64 recorder image and row")
console.log("REC READY: press P1 accelerate (Xbox A) to begin. Keep Lua Console open.")
console.log("Saving to: " .. directory .. session .. "_inputs.csv")
while not finished do emu.frameadvance() end
