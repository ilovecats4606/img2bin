# img2bin
Extract binary data from video of casio calc (96x31)
> [!NOTE]
> This project was inpsired by https://github.com/LifeEmu/img2bin, go give them a star!
>
> Massive thanks to [@u68](https://github.com/u68) who made basically whole thing, I am just add QOL improvement and publish it.
## Requirements
* Python 3.x  
* OpenCV for Python

## Usage
1. Run `python img2bin.py -o [outputfilename] [inputvideo]` in a console.
   
2. 3 new windows will pop up. There is a Video window (with control hotkeys at top), Warped + Bits window (currently it will say select 4 corners), and Controls (with faders). 
	* Select the top left, top right, bottom left, bottom right corners in the Video window. Alignment is important, align inside corner!

3. After placing the corners, the grid on the Video will appear.
	* In the Controls window, change Sample...le: 3 to 0.
	* Focus on Warped + Bits window and press O. This will prompt you to select an off bit in the Warped + Bits window. TIP: you can press T and this will toggle transparency and show a yellow block on the Video window matching where your cursor is.
	* Repeat for pressing N and selecting an on bit.

4. All setup is complete. You can now start saving ROM. The workflow is: space (start) -> the video changes to next frame -> space (pause) -> spam T to find any incorrect with the detection -> click on the Warped + Bits window to adjust -> press S to save -> repeat until done.

5. Once you are done (limit 190 btw), press E and this exports the ROM.

## Video Demo

[https://raw.githubusercontent.com/ilovecats4606/img2bin/main/img2bin_demo.mp4](https://github.com/user-attachments/assets/92806a68-3a83-420f-a940-8bc4e75d3d0d)

Very accurate. It works best when there's no pixel shadow.
## Notes
* this is basically 100% ai generated fyi. It is pretty bad
