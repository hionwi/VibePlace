package com.vibeplace.collector;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.res.ColorStateList;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.Vibrator;
import android.provider.Settings;
import android.view.Gravity;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.widget.*;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.File;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.*;

public class MainActivity extends Activity {
    private static final int BG=0xFFF4F6F3, INK=0xFF173E37, MUTED=0xFF65746D,
            LINE=0xFFDCE4DD, LIME=0xFFD7F281, WHITE=Color.WHITE;
    private static final int MIC_REQUEST=41, ZIP_REQUEST=42, PLACEMENT_ZIP_REQUEST=44;
    private final Handler main = new Handler(Looper.getMainLooper());
    private SharedPreferences prefs;
    private RecordStore store;
    private CaptureEngine engine;
    private RecognitionPanel recognition;
    private RecognitionModel model = RecognitionModel.available()[0];
    private JSONArray surfaces = new JSONArray();
    private String selectedId="", tab=BuildConfig.RECOGNIZER_ONLY ? "recognize" : "capture", status="";
    private String sessionLabel="", sessionDay="", placement="", phoneCase="Same phone case", notes="";
    private int orientation=-1;
    private boolean isTest=false, busy=false, exporting=false, destroyed=false;
    private File pending;
    private LinearLayout root, content, navigation;
    private TextView statusText, phaseText, timeText;
    private Button startButton;
    private SignalView signal;
    private ProgressBar progress;
    private JSONObject lastRecord;

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        prefs=getSharedPreferences("collector",MODE_PRIVATE);
        engine=new CaptureEngine(this);
        if (saved != null) {
            for (RecognitionModel item : RecognitionModel.available())
                if (item.name().equals(saved.getString("recognitionModel"))) model = item;
        }
        recognition=new RecognitionPanel(this, engine, model);
        if(BuildConfig.RECOGNIZER_ONLY) { render(); return; }
        store=new RecordStore(this);
        try { surfaces=new JSONArray(prefs.getString("surfaces","[]")); } catch(Exception ignored) { }
        selectedId=prefs.getString("selectedId", "");
        sessionLabel=prefs.getString("placementSessionLabel","");
        sessionDay=prefs.getString("placementSessionDay","");
        placement=prefs.getString("nextPlacement",""); phoneCase=prefs.getString("phoneCase","Same phone case");
        notes=prefs.getString("placementNotes",""); orientation=prefs.getInt("nextOrientation",-1);
        isTest=prefs.getBoolean("placementIsTest",false);
        refreshSessionDay();
        if (selectedSurface()==null && surfaces.length()>0) selectedId=surfaces.optJSONObject(0).optString("id");
        render();
    }

    private void persist() {
        if(BuildConfig.RECOGNIZER_ONLY) return;
        prefs.edit().putString("surfaces",surfaces.toString()).putString("selectedId",selectedId)
            .putString("placementSessionLabel",sessionLabel).putString("placementSessionDay",sessionDay)
            .putString("nextPlacement",placement).putString("phoneCase",phoneCase)
            .putString("placementNotes",notes).putInt("nextOrientation",orientation).putBoolean("placementIsTest",isTest).apply();
    }

    private void refreshSessionDay() {
        String today=PlacementProtocol.localDate();
        if(today.equals(sessionDay)&&!sessionLabel.isEmpty())return;
        sessionDay=today;
        sessionLabel=today+" / Round 1";
        placement="";orientation=-1;notes="";
    }

    private JSONObject selectedSurface() {
        for(int i=0;i<surfaces.length();i++) { JSONObject s=surfaces.optJSONObject(i); if(s!=null&&selectedId.equals(s.optString("id"))) return s; }
        return null;
    }

    private void render() {
        if(destroyed) return;
        root=new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setBackgroundColor(BG);
        root.setOnApplyWindowInsetsListener((v,insets)->{
            if(android.os.Build.VERSION.SDK_INT>=30) {
                android.graphics.Insets bars=insets.getInsets(WindowInsets.Type.systemBars()|WindowInsets.Type.displayCutout());
                v.setPadding(bars.left,bars.top,bars.right,bars.bottom);
            } else v.setPadding(insets.getSystemWindowInsetLeft(),insets.getSystemWindowInsetTop(),insets.getSystemWindowInsetRight(),insets.getSystemWindowInsetBottom());
            return android.os.Build.VERSION.SDK_INT>=30 ? WindowInsets.CONSUMED : insets.consumeSystemWindowInsets().consumeStableInsets();
        });
        setContentView(root);
        LinearLayout header=row(); header.setPadding(dp(24),dp(18),dp(24),dp(12));
        TextView brand=text("VibePlace",27,INK,true); header.addView(brand,new LinearLayout.LayoutParams(0,-2,1));
        root.addView(header);
        if(!BuildConfig.RECOGNIZER_ONLY) {
            navigation=row(); navigation.setPadding(dp(16),0,dp(16),dp(10));
            String[] names={"Collect","Batch","Records","Identify","Guide"}, ids={"capture","batch","records","recognize","guide"};
            for(int i=0;i<names.length;i++) { final String id=ids[i]; Button b=button(names[i],tab.equals(id)?INK:BG,tab.equals(id)?WHITE:MUTED); b.setOnClickListener(v->{if(id.equals("batch")){openBatch();return;}tab=id;render();}); LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,dp(46),1); lp.setMargins(dp(2),0,dp(2),0); navigation.addView(b,lp); }
            root.addView(navigation);
            updateRecognitionNavigation();
        }
        ScrollView scroll=new ScrollView(this); scroll.setFillViewport(true); scroll.setClipToPadding(false); root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        content=column(); content.setPadding(dp(24),dp(8),dp(24),dp(28)); scroll.addView(content);
        if(tab.equals("recognize")) recognition.attach(content); else if(tab.equals("capture")) renderCapture(); else if(tab.equals("records")) renderRecords(); else renderGuide();
        root.requestApplyInsets();
    }

    void updateRecognitionNavigation() {
        if (navigation == null) return;
        boolean enabled = !busy && !exporting && !recognition.isBusy();
        for (int i = 0; i < navigation.getChildCount(); i++) navigation.getChildAt(i).setEnabled(enabled);
    }

    void chooseRecognitionModel() {
        RecognitionModel[] choices = RecognitionModel.available();
        if (choices.length < 2 || recognition.isBusy()) return;
        String[] titles = new String[choices.length];
        int selected = 0;
        for (int i = 0; i < choices.length; i++) {
            titles[i] = choices[i].title;
            if (choices[i] == model) selected = i;
        }
        new AlertDialog.Builder(this).setTitle("Choose a model")
                .setSingleChoiceItems(titles, selected, (dialog, which) -> {
                    dialog.dismiss();
                    if (choices[which] == model || recognition.isBusy()) return;
                    recognition.close();
                    model = choices[which];
                    recognition = new RecognitionPanel(this, engine, model);
                    render();
                }).setNegativeButton("Cancel", null).show();
    }

    @Override protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        out.putString("recognitionModel", model.name());
    }

    private void renderCapture() {
        int completed=0;
        try { if (selectedSurface()!=null) completed=store.placementCount(selectedId,isTest); }
        catch (java.io.IOException error) { completed=-1; status=error.getMessage(); }
        String surfaceName=selectedSurface()==null?"Register a surface":selectedSurface().optString("name");
        content.addView(text("Placement collection",25,INK,true));
        margins(content,text("Rest the phone face up with its back on the surface. Record once at each spot.",14,MUTED,false),0,6,0,14);
        LinearLayout hero=card(INK); hero.setPadding(dp(22),dp(20),dp(22),dp(20));
        LinearLayout heroTop=row(); heroTop.addView(text(surfaceName,17,WHITE,true),new LinearLayout.LayoutParams(0,-2,1));
        heroTop.addView(text(isTest?"Debug placement":"Dataset placement",13,LIME,true)); hero.addView(heroTop);
        phaseText=text(busy?"Release the phone":"Saved placements on this surface",14,0xFFCADBD3,false); phaseText.setGravity(Gravity.CENTER); margins(hero,phaseText,0,14,0,0);
        timeText=text(completed<0?"—":Integer.toString(completed),43,WHITE,true); timeText.setGravity(Gravity.CENTER); hero.addView(timeText);
        signal=new SignalView(); hero.addView(signal,new LinearLayout.LayoutParams(-1,dp(34)));
        progress=new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal); progress.setMax(1000); progress.setProgressTintList(ColorStateList.valueOf(LIME)); progress.setProgressBackgroundTintList(ColorStateList.valueOf(0xFF3B5E51)); margins(hero,progress,0,10,0,10);
        String prompt=completed>0?"Lift the phone, choose another spot and set it down face up.":"Set the phone down, then tap below to record your first placement.";
        statusText=text(status.isEmpty()?prompt:status,14,0xFFE2ECE5,false); statusText.setGravity(Gravity.CENTER); statusText.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE); hero.addView(statusText);
        content.addView(hero); space(content,20);

        LinearLayout section=row(); section.addView(text("Surface",16,INK,true),new LinearLayout.LayoutParams(0,-2,1));
        Button add=button("+ Add",BG,INK); add.setEnabled(!busy); add.setOnClickListener(v->addSurface()); section.addView(add,new LinearLayout.LayoutParams(dp(88),dp(42))); content.addView(section);
        if(surfaces.length()==0) {
            Button empty=button("Register your first surface",WHITE,INK); empty.setEnabled(!busy); empty.setOnClickListener(v->addSurface()); margins(content,empty,0,8,0,0);
            margins(content,text("Give each surface a name, such as your desk or dining table.",12,MUTED,false),0,8,0,0);
        } else {
            Spinner spinner=new Spinner(this); List<String> labels=new ArrayList<>(); int idx=0;
            for(int i=0;i<surfaces.length();i++) { JSONObject s=surfaces.optJSONObject(i); labels.add(s.optString("name")+("unknown".equals(s.optString("kind"))?"  ·  Unregistered control":"")); if(s.optString("id").equals(selectedId)) idx=i; }
            ArrayAdapter<String> adapter=new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,labels); spinner.setAdapter(adapter); spinner.setSelection(idx); spinner.setBackground(round(WHITE,12)); spinner.setPadding(dp(10),0,dp(10),0); spinner.setEnabled(!busy);
            marginsHeight(content,spinner,0,7,0,7,54);
            spinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener(){ public void onNothingSelected(android.widget.AdapterView<?> p){} public void onItemSelected(android.widget.AdapterView<?> p,View v,int position,long id){ String next=surfaces.optJSONObject(position).optString("id"); if(!next.equals(selectedId)){selectedId=next;lastRecord=null;status="";placement="";orientation=-1;persist();render();} } });
        }
        space(content,14); content.addView(text("2-second vibration · Audio and acceleration",15,INK,true)); space(content,10);
        Button details=button("Placement and session details  ›",WHITE,INK); details.setGravity(Gravity.LEFT|Gravity.CENTER_VERTICAL); details.setPadding(dp(16),0,dp(16),0); details.setEnabled(!busy); details.setOnClickListener(v->editContext()); content.addView(details,new LinearLayout.LayoutParams(-1,dp(46)));
        margins(content,text(LegacyCollectionText.session(sessionLabel)+"\n"+LegacyCollectionText.phoneCase(phoneCase)+(placement.isEmpty()?"":"  ·  "+placement)+(orientation<0?"":"  ·  "+orientation+"°"),12,MUTED,false),2,7,0,14);
        String confirm=selectedSurface()==null?"Register a surface to start":(completed>0?"Moved and steady":"Phone is steady")+" · Record placement #"+(completed+1);
        startButton=button(busy?"Cancel recording":confirm,busy?0xFFF4DACC:INK,busy?0xFF793818:WHITE);
        startButton.setEnabled(completed>=0);
        startButton.setOnClickListener(v->{if(busy) cancelCapture();else requestCapture();});
        LinearLayout dock=column();dock.setPadding(dp(24),dp(10),dp(24),dp(12));dock.setBackgroundColor(BG);
        dock.addView(startButton,new LinearLayout.LayoutParams(-1,dp(54)));
        TextView foot=text("Recording starts when you tap. Take your hand off the phone.",12,MUTED,false); foot.setGravity(Gravity.CENTER); margins(dock,foot,0,8,0,0);root.addView(dock);
        if(lastRecord!=null&&!busy) { space(content,18); LinearLayout last=card(WHITE); last.addView(text("Latest recording saved",14,INK,true)); last.addView(text(lastRecord.optString("surface_name")+" · "+(lastRecord.optBoolean("is_test")?"Debug sample":"Dataset sample"),12,MUTED,false)); content.addView(last); }
    }

    private void addSurface() {
        LinearLayout form=column(); form.setPadding(dp(24),dp(10),dp(24),0);
        EditText name=edit("e.g. Bedroom desk by the window",""); form.addView(name);
        CheckBox unknown=new CheckBox(this); unknown.setText("Use as an unregistered control surface"); unknown.setTextSize(12); form.addView(unknown);
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Register a surface").setView(form).setNegativeButton("Cancel",null).setPositiveButton("Save",null).create();
        dialog.setOnShowListener(d->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            String value=name.getText().toString().trim(); if(value.isEmpty()){name.setError("Enter a surface name");return;}
            for(int i=0;i<surfaces.length();i++) if(value.equalsIgnoreCase(surfaces.optJSONObject(i).optString("name"))) {name.setError("That name is already in use. Add a location to distinguish it.");return;}
            try { JSONObject s=new JSONObject();selectedId=UUID.randomUUID().toString();s.put("id",selectedId);s.put("name",value);s.put("kind",unknown.isChecked()?"unknown":"registered");surfaces.put(s);lastRecord=null;status="";placement="";orientation=-1;persist();dialog.dismiss();render(); } catch(Exception e){showError(e.getMessage());}
        })); dialog.show();
    }

    private void editContext() {
        ScrollView sc=new ScrollView(this); LinearLayout form=column();form.setPadding(dp(24),dp(4),dp(24),dp(12));sc.addView(form);
        String displaySession=LegacyCollectionText.session(sessionLabel), displayCase=LegacyCollectionText.phoneCase(phoneCase);
        EditText session=field(form,"Session / date and round",displaySession), place=field(form,"Placement location",placement), casing=field(form,"Phone case",displayCase);
        form.addView(text("Rotation relative to the surface",12,MUTED,false));
        Spinner angle=new Spinner(this);angle.setAdapter(new ArrayAdapter<>(this,android.R.layout.simple_spinner_dropdown_item,new String[]{"Unspecified","0°","90°","180°","270°"}));angle.setSelection(orientation<0?0:1+orientation/90);form.addView(angle,new LinearLayout.LayoutParams(-1,dp(48)));
        EditText note=field(form,"Notes (noise, surface condition, etc.)",notes); note.setMinLines(2);
        CheckBox test=new CheckBox(this);test.setText("Mark as a debug sample and exclude from the dataset");test.setTextSize(12);test.setChecked(isTest);form.addView(test);
        AlertDialog dialog=new AlertDialog.Builder(this).setTitle("Placement details").setView(sc).setNegativeButton("Cancel",null).setPositiveButton("Save",null).create();
        dialog.setOnShowListener(d->dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            if(session.getText().toString().trim().isEmpty()){session.setError("Enter a session so training and test placements can be grouped.");return;}
            if(casing.getText().toString().trim().isEmpty()){casing.setError("Describe the case, or enter 'No case'.");return;}
            String enteredSession=session.getText().toString().trim(), enteredCase=casing.getText().toString().trim();
            if(!displaySession.equals(enteredSession))sessionLabel=enteredSession;
            if(!displayCase.equals(enteredCase))phoneCase=enteredCase;
            placement=place.getText().toString().trim();notes=note.getText().toString().trim();orientation=(angle.getSelectedItemPosition()-1)*90;isTest=test.isChecked();lastRecord=null;status="";persist();dialog.dismiss();render();
        }));dialog.show();
    }

    private void requestCapture() {
        if(busy||exporting||destroyed)return;
        if(BatchService.instance!=null&&BatchActivity.isActiveStatus(BatchService.instance.snapshot().optString("status"))){showError("A batch is running. Pause it in Batch first.");return;}
        if(selectedSurface()==null){addSurface();return;}
        Vibrator vib=(Vibrator)getSystemService(VIBRATOR_SERVICE);
        if(vib==null||!vib.hasVibrator()){showError("This device has no vibrator.");return;}
        if(Settings.System.getInt(getContentResolver(),Settings.System.HAPTIC_FEEDBACK_ENABLED,1)==0
                ||Settings.System.getInt(getContentResolver(),"haptic_feedback_intensity",-1)==0){
            new AlertDialog.Builder(this).setTitle("Enable touch feedback")
                .setMessage("Turn on Touch feedback under Sound & vibration > Vibration & haptics. Keep the same strength throughout collection.")
                .setNegativeButton("Cancel",null).setPositiveButton("Open sound settings",(d,w)->startActivity(new Intent(Settings.ACTION_SOUND_SETTINGS))).show();return;
        }
        if(checkSelfPermission(Manifest.permission.RECORD_AUDIO)!=PackageManager.PERMISSION_GRANTED){requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO},MIC_REQUEST);return;}
        busy=true;
        lastRecord=null;
        render();
        beginCapture();
    }

    private void beginCapture() {
        try {
            pending=store.createPlacementPending(); JSONObject ctx=placementContext();
            Intent battery=registerReceiver(null,new android.content.IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if(battery!=null){ctx.put("power_plugged_type",battery.getIntExtra(android.os.BatteryManager.EXTRA_PLUGGED,0));ctx.put("battery_level_percent",100.0*battery.getIntExtra(android.os.BatteryManager.EXTRA_LEVEL,0)/Math.max(1,battery.getIntExtra(android.os.BatteryManager.EXTRA_SCALE,100)));}
            CaptureEngine.Config config=new CaptureEngine.Config(); config.directory=pending;config.durationMs=PlacementProtocol.DURATION_MS;config.requireAccelerometer=true;config.context=ctx;
            phaseText.setText("Recording");timeText.setText("0.0 s");statusText.setText("Keep the phone and surface still");
            engine.start(config,new CaptureEngine.Listener(){
                @Override public void onProgress(int elapsed,int total,double rms,double peak){
                    if(destroyed)return;progress.setProgress((int)(1000L*elapsed/Math.max(total,1)));timeText.setText(String.format(Locale.US,"%.1f s",elapsed/1000.0));signal.add(rms);
                }
                @Override public void onComplete(JSONObject metadata){
                    try { store.commit(pending,metadata);pending=null;lastRecord=metadata;
                        placement=""; orientation=-1; persist();
                        status="Placement #"+metadata.getInt("placement_number")+" saved. Lift the phone and set it down face up in a new spot.";
                        if(!destroyed) Toast.makeText(MainActivity.this,"Saved. Lift the phone and choose a new spot.",Toast.LENGTH_SHORT).show();
                        JSONObject q=metadata.optJSONObject("quality");if(q!=null&&(q.optBoolean("clipping_warning")||q.optBoolean("low_level_warning")||q.optBoolean("read_stall_warning")))status+="\nCheck signal quality: "+(q.optBoolean("clipping_warning")?"Clipping ":"")+(q.optBoolean("low_level_warning")?"Low volume ":"")+(q.optBoolean("read_stall_warning")?"Audio read delay ":""); }
                    catch(Exception e){status="Could not finish saving. Raw data is available for recovery: "+e.getMessage();pending=null;}
                    finishCapture();
                }
                @Override public void onError(String message){ if(pending!=null){store.discard(pending);pending=null;}status="Recording not saved · "+message;finishCapture(); }
            });
        } catch(Exception e){if(pending!=null){store.discard(pending);pending=null;}status="Could not start: "+e.getMessage();finishCapture();}
    }

    private void finishCapture(){busy=false;if(destroyed)return;render();}
    private void cancelCapture(){
        if(engine.isRunning()){engine.cancel();if(statusText!=null)statusText.setText("Stopping recording");}
    }
    @Override protected void onPause(){super.onPause();if(busy)cancelCapture();recognition.cancel();persist();}
    @Override protected void onRestart(){super.onRestart();if(!BuildConfig.RECOGNIZER_ONLY&&!busy){refreshSessionDay();status="";lastRecord=null;render();}}
    @Override protected void onDestroy(){destroyed=true;recognition.close();engine.cancel();super.onDestroy();}
    @Override public void onRequestPermissionsResult(int request,String[] permissions,int[] grants){
        super.onRequestPermissionsResult(request,permissions,grants);
        if(request==RecognitionPanel.MIC_REQUEST){recognition.onPermission(grants.length>0&&grants[0]==PackageManager.PERMISSION_GRANTED);return;}
        if(request==MIC_REQUEST){if(grants.length>0&&grants[0]==PackageManager.PERMISSION_GRANTED)requestCapture();else new AlertDialog.Builder(this).setTitle("Microphone access required").setMessage("VibePlace uses the microphone to record the surface's response to vibration. Allow recording to continue.").setNegativeButton("Close",null).setPositiveButton("Open app settings",(d,w)->startActivity(new Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,Uri.parse("package:"+getPackageName())))).show();}
    }

    private void renderRecords(){
        List<JSONObject> records=store.list();int testCount=0;Set<String> names=new HashSet<>();for(JSONObject r:records){if(r.optBoolean("is_test"))testCount++;names.add(r.optString("surface_id"));}
        LinearLayout summary=card(INK);summary.addView(text("YOUR DATASET",10,LIME,true));space(summary,8);summary.addView(text(records.size()+" recordings",34,WHITE,true));summary.addView(text(names.size()+" surfaces  ·  "+testCount+" debug samples",13,0xFFCADBD3,false));content.addView(summary);space(content,16);
        int placements=0;
        for(JSONObject r:records) if(PlacementProtocol.matches(r)&&!r.optBoolean("is_test"))placements++;
        Button guided=button(exporting?"Packing files…":"Export face-up dataset · "+placements+" records",INK,WHITE);
        guided.setEnabled(!exporting&&placements>0);guided.setOnClickListener(v->chooseExport(true));content.addView(guided,new LinearLayout.LayoutParams(-1,dp(52)));
        Button export=button("Export all records",WHITE,INK);export.setEnabled(!exporting&&!records.isEmpty());export.setOnClickListener(v->chooseExport(false));content.addView(export,new LinearLayout.LayoutParams(-1,dp(46)));
        margins(content,text("The ZIP contains raw audio, accelerometer readings and a placement ID for each record.",12,MUTED,false),0,10,0,20);
        if(records.isEmpty()){LinearLayout empty=card(WHITE);empty.addView(text("Record your first placement",16,INK,true));space(empty,8);empty.addView(text("Register a surface in Collect, choose the placement details and start recording.",13,MUTED,false));content.addView(empty);}
        int shown=0;for(JSONObject record:records){if(shown++>=80)break;
            LinearLayout card=card(WHITE);LinearLayout top=row();top.addView(text(record.optString("surface_name","Unnamed"),16,INK,true),new LinearLayout.LayoutParams(0,-2,1));TextView badge=text(record.optBoolean("is_test")?"Debug":"#"+record.optInt("trial_number"),11,MUTED,true);top.addView(badge);card.addView(top);
            JSONObject vib=record.optJSONObject("vibration"), audio=record.optJSONObject("audio");
            String id=record.optString("record_id","");String label=LegacyCollectionText.session(record.optString("session_label",""));
            String placementText=record.has("placement_number")?"Placement #"+record.optInt("placement_number")+"  ":"";
            space(card,6);card.addView(text(label+"\n"+placementText+record.optString("placement")+(record.isNull("orientation_degrees")?"":" · "+record.optInt("orientation_degrees")+"°")+" · "+(vib!=null&&vib.optBoolean("requested",vib.optBoolean("enabled"))?"Vibration":"Audio only")+"\n"+id,11,MUTED,false));
            card.setOnClickListener(v->showRecord(record));content.addView(card);space(content,10);
        }
        if(records.size()>80)content.addView(text("Showing the latest 80. The ZIP contains all "+records.size()+" records.",12,MUTED,false));
        space(content,6);TextView tip=text("Recordings are stored on this phone. Export them before uninstalling the app.",11,MUTED,false);content.addView(tip);
    }

    private void showRecord(JSONObject record){
        ScrollView sc=new ScrollView(this);TextView body=text("",12,INK,false);body.setTextIsSelectable(true);body.setTypeface(Typeface.MONOSPACE);body.setPadding(dp(22),dp(12),dp(22),dp(18));try{JSONObject safe=new JSONObject(record.toString());safe.remove("recordDirectory");body.setText(safe.toString(2));}catch(Exception e){body.setText(record.toString());}sc.addView(body);
        new AlertDialog.Builder(this).setTitle(record.optString("surface_name")).setView(sc).setPositiveButton("Done",null).show();
    }

    private void chooseExport(boolean guided){
        Intent intent=new Intent(Intent.ACTION_CREATE_DOCUMENT);intent.addCategory(Intent.CATEGORY_OPENABLE);intent.setType("application/zip");intent.putExtra(Intent.EXTRA_TITLE,(guided?"VibePlace_face_up_2s_":"VibePlace_")+new SimpleDateFormat("yyyyMMdd_HHmmss",Locale.US).format(new Date())+".zip");startActivityForResult(intent,guided?PLACEMENT_ZIP_REQUEST:ZIP_REQUEST);
    }
    @Override protected void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if((request==ZIP_REQUEST||request==PLACEMENT_ZIP_REQUEST)&&result==RESULT_OK&&data!=null&&data.getData()!=null){Uri uri=data.getData();exporting=true;render();
            new Thread(()->{String error=null;try(OutputStream out=getContentResolver().openOutputStream(uri,"wt")){if(out==null)throw new java.io.IOException("Could not open the export file");if(request==PLACEMENT_ZIP_REQUEST)store.exportPlacements(out);else store.exportZip(out);}catch(Exception e){error=e.getMessage();}String problem=error;main.post(()->{exporting=false;if(destroyed)return;render();if(problem==null)new AlertDialog.Builder(this).setTitle("Export complete").setMessage("The ZIP was saved to the location you selected. The original recordings are on this phone.").setPositiveButton("Done",null).show();else showError("Could not complete the export. Try again: "+problem);});},"dataset-export").start();
        }
    }

    private void renderGuide(){
        content.addView(text("Collection and recognition guide",28,INK,true));margins(content,text("VibePlace "+BuildConfig.VERSION_NAME,12,MUTED,false),0,8,0,20);
        guide("Identify", "Identify a surface", "Open Identify, lay the phone flat and tap Identify surface. Release the phone and wait for the vibration to finish. The phone displays the predicted surface and elapsed time.");
        guide("Batch", "Batch collection", "Select a surface in Collect, then open Batch. The default target is 20 placements. Lift the phone and move it after each recording. You can upload a completed batch to your SSH server.");
        guide("1", "Register each surface", "Give each desk or table its own name. Register unfamiliar control surfaces individually so you can reserve different surfaces for validation and testing.");
        guide("2", "Keep conditions consistent", "Use the same phone and case, with the screen up. Lift and replace the phone before each recording and note the position and rotation. For dataset collection, unplug USB and keep the charging setup consistent.");
        guide("3", "Record when steady", "Set the phone down screen up. Tap to record and let go. Once the phone is steady it vibrates for 2 seconds. The placement count updates when the recording is saved.");
        guide("4", "Move between recordings", "Pick up the phone and move to a new spot after each recording. You can log position and rotation each time. Debug and dataset samples have separate counts.");
        guide("5", "Export the dataset", "In Records, select Export face-up dataset. Audio includes a short lead-in and tail. Use the vibration timestamp in the metadata to align recordings.");
        space(content,18);content.addView(text(android.os.Build.MANUFACTURER+" "+android.os.Build.MODEL+" · Android "+android.os.Build.VERSION.RELEASE+"\nNetwork access is used for SSH transfers. Your password is held in memory for the current app session.",11,MUTED,false));
    }

    private JSONObject placementContext() throws org.json.JSONException {
            refreshSessionDay();
            JSONObject s=selectedSurface();JSONObject ctx=new JSONObject();
            if(s!=null){ctx.put("surface_id",selectedId);ctx.put("surface_name",s.optString("name"));ctx.put("surface_kind",s.optString("kind"));}
            ctx.put("session_label",sessionLabel);ctx.put("placement",placement);ctx.put("orientation_degrees",orientation<0?JSONObject.NULL:orientation);ctx.put("phone_case",phoneCase);ctx.put("notes",notes);
            ctx.put("is_test",isTest);ctx.put("timezone_id",TimeZone.getDefault().getID());
            PlacementProtocol.apply(ctx);
            return ctx;
    }

    private void openBatch(){
        try{
            tab="capture"; status=""; lastRecord=null;
            startActivity(new Intent(this,BatchActivity.class).putExtra("context",placementContext().toString()));
            placement=""; orientation=-1; persist();
        }catch(Exception error){showError(error.getMessage());}
    }

    private void guide(String n,String title,String body){LinearLayout c=card(WHITE);c.addView(text(n+"  /  "+title,16,INK,true));space(c,8);TextView t=text(body,13,MUTED,false);t.setLineSpacing(dp(4),1f);c.addView(t);content.addView(c);space(content,12);}
    private void showError(String message){if(!destroyed)new AlertDialog.Builder(this).setTitle("VibePlace").setMessage(message==null?"An unexpected error occurred":message).setPositiveButton("OK",null).show();}
    private EditText field(LinearLayout p,String label,String value){p.addView(text(label,12,MUTED,false));EditText e=edit(label,value);p.addView(e,new LinearLayout.LayoutParams(-1,-2));space(p,10);return e;}
    private EditText edit(String hint,String value){EditText e=new EditText(this);e.setText(value);e.setHint(hint);e.setTextSize(15);e.setSingleLine(true);e.setSelectAllOnFocus(false);e.setTextColor(INK);e.setPadding(0,dp(10),0,dp(10));return e;}
    private TextView text(String value,int sp,int color,boolean bold){TextView t=new TextView(this);t.setText(value);t.setTextSize(sp);t.setTextColor(color);if(bold)t.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));return t;}
    private Button button(String value,int background,int foreground){Button b=new Button(this);b.setText(value);b.setTextSize(13);b.setAllCaps(false);b.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));b.setTextColor(foreground);b.setBackground(round(background,12));b.setMinHeight(0);b.setMinimumHeight(0);b.setMinWidth(0);b.setMinimumWidth(0);b.setPadding(dp(8),dp(6),dp(8),dp(6));b.setStateListAnimator(null);return b;}
    private GradientDrawable round(int color,int radius){GradientDrawable d=new GradientDrawable();d.setColor(color);d.setCornerRadius(dp(radius));return d;}
    private LinearLayout column(){LinearLayout l=new LinearLayout(this);l.setOrientation(LinearLayout.VERTICAL);return l;}
    private LinearLayout row(){LinearLayout l=new LinearLayout(this);l.setGravity(Gravity.CENTER_VERTICAL);return l;}
    private LinearLayout card(int color){LinearLayout l=column();l.setBackground(round(color,18));l.setPadding(dp(18),dp(18),dp(18),dp(18));return l;}
    private void space(LinearLayout p,int height){p.addView(new View(this),new LinearLayout.LayoutParams(1,dp(height)));}
    private void weighted(LinearLayout p,View v,int h){LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(0,dp(h),1);lp.setMargins(dp(3),0,dp(3),0);p.addView(v,lp);}
    private void margins(LinearLayout p,View v,int l,int t,int r,int b){LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,-2);lp.setMargins(dp(l),dp(t),dp(r),dp(b));p.addView(v,lp);}
    private void marginsHeight(LinearLayout p,View v,int l,int t,int r,int b,int h){LinearLayout.LayoutParams lp=new LinearLayout.LayoutParams(-1,dp(h));lp.setMargins(dp(l),dp(t),dp(r),dp(b));p.addView(v,lp);}
    private int dp(float value){return Math.round(value*getResources().getDisplayMetrics().density);}

    private class SignalView extends View {
        private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);private final float[] levels=new float[44];private int cursor=0;
        SignalView(){super(MainActivity.this);setContentDescription("Recording audio level");}
        void add(double rms){levels[cursor++%levels.length]=(float)Math.min(1,Math.max(0,rms<=1?rms*12:rms/2700.0));invalidate();}
        @Override protected void onDraw(Canvas canvas){super.onDraw(canvas);float step=getWidth()/(float)levels.length;paint.setStrokeWidth(dp(3));paint.setStrokeCap(Paint.Cap.ROUND);for(int i=0;i<levels.length;i++){float value=levels[(cursor+i)%levels.length];float height=dp(2)+value*(getHeight()*.85f);paint.setColor(value>0?LIME:0xFF567565);float x=step*(i+.5f);canvas.drawLine(x,(getHeight()-height)/2,x,(getHeight()+height)/2,paint);}}
    }
}
